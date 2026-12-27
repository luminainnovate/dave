import asyncio
import httpx
import inspect
import json
import logging
import os
import re
import subprocess
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from typing import Optional

import confluence_client
import docs_writer
import jira_auth
import jira_client
import jira_runner
import mover
import owui
import owui_push
import repo_tools
import ship
import tracer


# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("Bob-Orchestrator")

# --- STRICT MODEL CONFIG ---
# Each model role is a dict: model name, provider type, and API base URL.
# Supported providers: "ollama", "lmstudio", "llamacpp", "vllm"
# EXPERT_CONFIG = {
#    "model": "unsloth/Qwen3.8-27B-GGUF:Q5_K_M",
#     "provider": "llamacpp",
#     "base_url": "http://localhost:8081",
# }
# PORT 8081, NOT 8080. 8080 is the default for approximately every dev HTTP
# server, and the project this pipeline was being used to fix serves its own API
# there (Backend/.env.example: PORT=8080). Bring that app up to test a fix while
# a pass is running and llama-server cannot bind:
#
#   E srv start: couldn't bind HTTP server socket, hostname: 0.0.0.0, port: 8080
#
# The spawn then dies with exit code 1 and the design pass fails on a model that
# never loaded - which looks like a GPU or model problem and is neither. Wanting
# the app running while diagnosing it is the normal case, not an edge case, so
# the model server keeps a port nothing else wants. Changing it here means
# changing every base_url in cline-builder/agent_config.json too; the container
# reaches the same process through host.docker.internal.
# The llama.cpp expert, kept here as a one-block switch back. Everything it
# needs (LLAMACPP_*, _start_llamacpp_server, the janitor's auto-stop) is intact;
# nothing below is vllm-only except the provider branches.
# EXPERT_CONFIG = {
#     "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
#     "provider": "llamacpp",
#     "base_url": "http://localhost:8081",
# }
#
# The vLLM expert (../HyperQwen/qwen4), and the reason its lifecycle looks nothing
# like llama.cpp's: vLLM preallocates against GPU_UTIL and holds that VRAM for
# the container's whole life. There is no cheap unload. So this provider is
# RESIDENT - the orchestrator never starts or stops it, it only checks that it
# is up. `docker compose up -d` in HyperQwen/qwen4 owns it, and
# the card is its for as long as it runs.
#
# The consequence to know about: ComfyUI and the build pipeline can no longer
# take the GPU back by evicting the expert. free_comfyui() still releases what
# ComfyUI holds, but the ~20 GB under vLLM stays put. If you need the card for
# something else, stop the container.
EXPERT_CONFIG = {
    "model": "qwen4",                # --served-model-name in HyperQwen/qwen4/serve.sh
    "provider": "vllm",
    "base_url": "http://localhost:18020",
}
# EXPERT_CONFIG = {
#    "model": "qwen3.8:27b",
#     "provider": "ollama",
#     "base_url": "http://localhost:11434",
# }
ROUTER_CONFIG = {
    "model": "qwen2.5:1.5b",
    "provider": "ollama",
    "base_url": "http://localhost:11434",
}

# --- Router placement ---
# The Router runs in system RAM, not VRAM. num_gpu=0 is an Ollama-native option
# (it has no equivalent on the OpenAI-compatible /v1 path, so this only takes
# effect while ROUTER_CONFIG stays on the ollama provider).
#
# Two reasons, both measured on qwen2.5:1.5b:
#
#  - It costs VRAM the Expert now needs. On the chat path the Router was being
#    handed num_ctx=EXPERT_CTX, which is 1.56 GiB of weights+KV; at
#    LLAMACPP_SERVER_CTX there are ~577 MiB spare. A simple chat query arriving
#    during a warm build was a collision waiting to happen.
#  - It is FASTER off the GPU. The old keep_alive=0 existed to protect VRAM, so
#    every triage paid a full load: 2.7-3.0s per call. Resident in RAM it is
#    0.58-0.90s, because nothing has to be evicted to make room for it.
#
# Long prompts will be slower on CPU than they were on GPU. Triage caps its
# input at 1000 chars so it never notices; the chat path has no such cap, which
# is the one place this trade is visible.
ROUTER_ON_CPU = True
ROUTER_KEEP_ALIVE = "30m"  # free to hold, now that holding it costs no VRAM
# Hard ceiling on tokens a background/triage Router call may generate. These are
# titles, tags and JSON verdicts; a 1.5B model that fails to emit a stop token
# otherwise loops (with context shift) for as long as it is left, and the
# orchestrator holds the GPU lock waiting on it.
ROUTER_BACKGROUND_MAX_TOKENS = 512
# Wall-clock ceiling for the same calls. The token cap bounds a looping model;
# this bounds everything else (a wedged backend, a dead connection), which the
# 700s httpx timeout does not: that is a gap between bytes, and a stream that keeps
# emitting never trips it.
ROUTER_BACKGROUND_TIMEOUT = 90.0
ROUTER_CTX = 8192          # generous for triage-grade turns; EXPERT_CTX was not
                           # a considered value here, just the fall-through


def _router_options(**overrides) -> dict:
    """Sampling/placement options for a Router call, with CPU pinning applied."""
    options = {"temperature": 0.0, "num_ctx": ROUTER_CTX}
    options.update(overrides)
    if ROUTER_ON_CPU:
        options["num_gpu"] = 0
    return options

# Shorthand names (derived from config, used in routing logic throughout)
EXPERT_MODEL = EXPERT_CONFIG["model"]
ROUTER_MODEL = ROUTER_CONFIG["model"]
DEFAULT_EXPERT_MODEL = "qwen3.8:27b" # Keep this as default, if you know what youre doing, you can change it with the PARAMS_GENERAL/PARAMS_CODING

# The only GPU any inference process may touch. The GTX 1650 in this box is
# desktop-UI only and must never hold model weights or KV - see the
# CUDA_VISIBLE_DEVICES note in _ensure_llamacpp_server. Ollama is pinned to the
# same card out-of-band, in /etc/systemd/system/ollama.service.d/override.conf.
GPU_3090_UUID = "GPU-e37b46d3-a978-4dcf-90d7-11733a101f8f"

# llama.cpp managed process settings (only used when provider is "llamacpp")
LLAMACPP_BINARY = "/home/jonathan/.local/bin/llama"  # llama.app unified binary (serves via the `serve` subcommand)
# KV cache quantisation. Not optional at LLAMACPP_SERVER_CTX: f16 KV does not
# fit beside a 27B Q4 on a 24GB card at this window, and -ngl all would fail.
#
# What a token actually costs here, from the GGUF metadata (arch qwen35):
# block_count 65 with nextn_predict_layers 1 = 64 real layers, and
# full_attention_interval 4 means only 16 of them hold a KV cache - the rest are
# SSM layers whose state is constant-size and context-independent. With
# head_count_kv 4 and key/value_length 256 that is
#   16 layers x 2 (K+V) x 1024 dims x 1.0625 B (q8_0) = 34 KiB/token
# so 32768 tokens of window costs 1088 MiB, and the 163840 below costs 5440 MiB.
#
# The earlier note here said the whole thing loads at 23999 MiB of 24576 leaving
# ~577 MiB. That measurement predates --no-mmproj in the spawn args: the BF16
# vision tower is no longer loaded and ~2.5 GB came back. Measured at 131072 it
# sat at 21503 MiB (16.35 GiB weights + 4.25 GiB KV + ~0.4 GiB compute/CUDA
# context), and 163840 should land near 22591 MiB - roughly 1.9 GiB spare.
# That spare margin is the real cost of this setting: any other process that
# wakes up on the GPU mid-build eats into it. The desktop now lives on the
# GTX 1650, which is what makes the margin trustworthy.
LLAMACPP_DEFAULT_ARGS = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]

COMFYUI_URL = "http://localhost:8188"

# The window the shared llama.cpp server is started with. This is a property of
# the SERVER, not of whoever asked for it: distill and the Cline agent talk to
# one process, and the larger requirement wins.
#
# 128k because the Cline CLI hardcodes contextWindow=128000 for every
# openai-compatible provider (verified in its binary) and there is no flag to
# tell it otherwise. Its context compaction fires against that figure, so on a
# 64k server compaction never triggered before the real wall: the conversation
# grew 25883 -> 32903 -> 38153 -> 45445 -> 53384 -> 61927 -> 65535 and the run
# died on 'length' with a half-emitted tool call one turn earlier. Anything
# below Cline's assumption reproduces that.
#
# It only fits with KV quantisation - see LLAMACPP_DEFAULT_ARGS.
#
# 160k, not 128k, and the extra 32k is deliberately NOT handed to any caller -
# it is headroom. Cline compacts against its hardcoded 128000 and DISTILL_CTX
# builds prompts up to 131072, so on a 131072 server a maximal prompt left ~3k
# tokens for the reply against an n_predict of 16384. That is the same shape as
# the failure this constant was raised to fix, one layer up: not "the prompt is
# rejected" but "the generation runs off the end mid-tool-call". At 163840 a
# 128k-compacted conversation has ~35k tokens of room to answer in.
#
# 196608 also fits (~448 MiB spare) and 262144 - the model's trained maximum per
# qwen35.context_length - does not: it needs 8704 MiB of KV and comes up ~1.7 GiB
# short at q8_0. Dropping to q5_1 KV would buy it, which is not a trade worth
# making for an agent that writes code.
LLAMACPP_SERVER_CTX = 163840

# How long a llama.cpp server gets to answer /health before the load is called
# failed. Both the waiter and the background poller read this - they were two
# separate 120.0 literals, which is the kind of pair that drifts.
#
# 120s was sized for the old 64k f16 load and is not the measured cost of this
# one. Warm loads here are ~5s at 8k and ~20-26s at 128k with q8_0 KV, so the
# budget is generous either way; it exists for the cold case (a 16.7GB read
# that is not in page cache, behind a GPU lock that may already be held by
# another load). A start that genuinely needs longer than this is not slow,
# it is stuck, and should fail rather than hold the pipeline open.
LLAMACPP_STARTUP_TIMEOUT = 300.0

# --- vLLM (resident, externally managed) settings ---
# Only used when a config's provider is "vllm". The orchestrator does not spawn
# this server; qwen-serving's docker compose does.
#
# Auth: qwen-serving leaves the API unauthenticated unless VLLM_API_KEY is set.
# Set the same value in this process's environment and every backend call to a
# vLLM base_url picks up a bearer token; leave it unset for localhost-only use
# and nothing is sent. Ollama and ComfyUI never see it - _auth_headers matches
# on the URL, not on a shared client default.
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "").strip()
# How long to wait for /health when a request finds the server not yet ready.
# A cold vLLM start is torch.compile + CUDA graphs + FlashInfer JIT; qwen-serving's
# own compose healthcheck budgets 900s for it. This is not a startup timeout -
# nothing here starts the server - it is how long a request will sit waiting for
# a container someone else just brought up.
VLLM_READY_TIMEOUT = 900.0
VLLM_HEALTH_INTERVAL = 3.0
# How long AFTER the expert warm window expires the janitor waits before sleeping
# the engine. 0 disables idle sleeping entirely.
#
# Deliberately not expert_warm_until itself, which is what the llama.cpp
# auto-stop used. The two evictions are not the same trade:
#
#   llama.cpp: stopping frees VRAM and costs a process restart to undo. There is
#   no cache to lose, so evicting the moment the window expires is free.
#
#   vLLM: sleeping frees VRAM and costs 2.6 s to undo - but it also DISCARDS THE
#   PREFIX CACHE, and at CTX=long a 112k-token document costs 251 s to re-prefill
#   against 5.9 s cached. Sleeping on the 700 s warm timer would mean anyone who
#   steps away from a long document mid-session pays four minutes to resume.
#
# So this is a second, longer timer stacked on the first: the expert must have
# been cold for the warm window AND this again (~42 minutes total idle) before
# its VRAM is worth more than its cache. Nothing on the request path sleeps.
VLLM_SLEEP_AFTER_IDLE = 1800.0

EXPERT_CTX = 98304    # Context the EXPERT's own calls are budgeted against (96k).
                      # Deliberately below LLAMACPP_SERVER_CTX, but no longer by
                      # half. "Using less of it is free" was only true of the
                      # VRAM: every CONTEXT BUDGET fraction below is derived from
                      # this number, so 65536 was pruning against a 64k ceiling on
                      # a server that had 128k idle. Measured cost of that -
                      #   [Safety Monitor] Pruning context: 115922 chars > 88473
                      # - is 27449 chars of conversation thrown away, where 88473
                      # is exactly EXPERT_CTX * 3 * HISTORY_BUDGET_FRACTION. The
                      # prompt that survived was ~29k tokens on a 131072 server.
                      #
                      # 96k rather than the full window on purpose. The fractions
                      # sum to 0.75, so the remaining 25% has to cover
                      # PROJECT_CONTEXT, the tool schemas and the reply - and the
                      # reply alone is capped at 16384. At EXPERT_CTX ==
                      # LLAMACPP_SERVER_CTX that remainder is the only thing
                      # between a full history and exceed_context_size_error;
                      # here there are ~65k tokens of server window spare.
DISTILL_CTX = 131072  # Context for the distillation engine. Reaches the container
                      # as EXPERT_CTX (see the pipeline launch below), where it is
                      # the ceiling solve_addendum_budget divides up.
                      #
                      # Was 65536, and unlike EXPERT_CTX that was not free. A
                      # bugfix pass whose payload is ~39k tokens of conversation
                      # left ~2.9k tokens for evidence: a 4-file blocker asking
                      # for 65678 chars got 8607, enough for one truncated file.
                      # 128k is what makes a multi-file blocker answerable in a
                      # single round.
                      #
                      # Held at 131072 while LLAMACPP_SERVER_CTX went to 163840,
                      # so this is no longer the server's whole window - the gap
                      # is reply headroom, not an oversight. solve_addendum_budget
                      # divides up the PROMPT and knows nothing about what the
                      # model then generates; at DISTILL_CTX == the server window
                      # a maximal payload leaves the reply nowhere to go.
                      #
                      # Costs no VRAM: llama.cpp allocates the KV cache for the
                      # server's -c up front, so a smaller window here reserved
                      # the memory and then declined to use it. Raise
                      # LLAMACPP_SERVER_CTX first if this ever goes above it -
                      # the server is the real ceiling and rejects an over-long
                      # prompt outright with exceed_context_size_error.
CLINE_CTX = 131072    # Window the Cline agent is EXPECTED to run at. This is an
                      # assertion, not a setting - entrypoint.sh reads the window
                      # actually in force from the server and aborts the build if
                      # it is short of what Cline assumes. Raising this alone does
                      # nothing; raise LLAMACPP_SERVER_CTX with it.
                      #
                      # Two different checks, and only one of them is fatal:
                      # assert_cline_ctx() aborts when the server is below
                      # CLINE_ASSUMED_CTX (128000, hardcoded in the Cline binary),
                      # and merely warns when the server disagrees with THIS
                      # value. Under the vllm provider the ceiling is MAX_LEN in
                      # qwen-serving/.env, not LLAMACPP_SERVER_CTX: 131072, which
                      # is what a 5.2 GiB pinned KV pool holds at int8 KV. 163840
                      # was tried and vLLM refused to boot (it needs 6.77 GiB),
                      # so this tracks the vLLM window now. Still only ~3k above
                      # CLINE_ASSUMED_CTX, which is the tightest this may be.
                      # So this tracks the server's real window to keep the
                      # banner honest and the warning quiet - it is a description
                      # of the window, not a claim about where Cline compacts.
                      # Keep it in step with entrypoint.sh's own default.

# --- BUILD CONTAINER NETWORKING ---
# Compose override that joins cline-builder to the database's network. See the
# header of docker-compose.veriform.yml for the full reasoning; the short version
# is that veriform's Postgres publishes on 127.0.0.1:5432 only, so the builder
# reaching the host at the bridge gateway finds nothing listening, and every
# DB-backed gate dies ECONNREFUSED.
#
# Applied CONDITIONALLY, which is the whole reason this is not simply added to
# the launch command. The override declares `backend_default` as an external
# network; compose fails outright when an external network does not exist, so an
# unconditional -f would break every build on a box where veriform's stack is
# down - including builds that never touch a database.
#
# The failure this fixes was invisible rather than loud: entrypoint.sh classifies
# a refused connection as an environment fault, skips the gate, and self-reports
# completion. A build without this override cannot prove anything about
# persistence, but it still finishes green.
PIPELINE_COMPOSE_FILE = "docker-compose.yml"
PIPELINE_COMPOSE_OVERRIDE = "docker-compose.veriform.yml"
PIPELINE_COMPOSE_OVERRIDE_NET = "backend_default"

# Projects whose builds get services of their own, keyed by the project name a
# workspace folder starts with (`veriform-ui_e6b3b8906f60` -> `veriform-ui`).
# Preferred over PIPELINE_COMPOSE_OVERRIDE: a fresh, CI-shaped Postgres and
# Redis per build, instead of the developer's dev stack - which has to be up,
# has to have its passwords copied into .env, and carries one build's schema
# into the next. See docker-compose.ephemeral-veriform.yml.
EPHEMERAL_SERVICES = {
    "veriform-ui": "docker-compose.ephemeral-veriform.yml",
}
# The services those overrides define. Removed before each build so it starts
# on an empty database, and after it ends so nothing outlives it.
EPHEMERAL_SERVICE_NAMES = ("build-postgres", "build-redis")

# Tool-calling budget for one turn. Each hop is a full Expert inference over the
# whole conversation, so this is the main lever on how long a tool-using turn
# takes. Write turns need more: read -> edit -> verify is three hops for a single
# file, before any correction.
AGENT_MAX_HOPS = 8        # read-only turns
AGENT_MAX_HOPS_WRITE = 12  # write-enabled turns

# --- CONTEXT BUDGET ---
# Everything the orchestrator puts in front of the Expert is sized against
# EXPERT_CTX rather than against standalone literals, so halving the window
# halves the budgets with it instead of silently overflowing.
#
# The divisor matches distill.py's est_tokens(): deliberately pessimistic, so a
# budget error costs headroom rather than a truncated prompt.
CHARS_PER_TOKEN_DENSE = 3

# Raw conversation history. The remainder covers what the pruner never sees -
# PROJECT_CONTEXT, tool schemas, tool results, and the reply itself.
HISTORY_BUDGET_FRACTION = 0.45

# @file mentions. These are read whole off disk into the system message, after
# the pruner has already run, so nothing downstream bounds them.
MENTION_BUDGET_FRACTION = 0.08

# Tool results across one turn. A write turn is 12 hops and each hop can return
# a full file, so the per-turn total is the figure that matters, not the
# per-call one.
TOOL_RESULT_BUDGET_FRACTION = 0.22

# Smallest useful clipped tool result. Under this, suppress and say so.
TOOL_RESULT_MIN_CHARS = 512

# --- STATE MANAGEMENT ---
gpu_lock = asyncio.Lock()
http_client: httpx.AsyncClient = None
vram_locked = False
expert_warm_until = 0
# Wall clock of the last turn that actually used the Expert.
#
# Deliberately NOT expert_warm_until, which is a deadline and is reset to 0 all
# over this file to mean "not warm any more". The janitor needs a last USE, and
# reading a cleared deadline as one is how it came to compute idleness against
# the epoch: `now > 0 + VLLM_SLEEP_AFTER_IDLE` is true for every clock since
# 1970, so a freshly started orchestrator slept a working engine on its first
# five-minute tick and logged "~29821919 min idle" while doing it.
expert_last_used = time.time()
# Build containers launched and not yet seen to exit, by container name.
#
# The vLLM expert is a SHARED resident server and a builder talks to it DIRECTLY
# - that traffic never passes through this process, so neither the warm timer
# nor the sleep timer can see a build working. While this set is non-empty the
# engine is somebody's backend: an exiting sibling container may not sleep it
# and neither may the idle janitor. _docker_safety_monitor owns the removals.
_live_builds: set = set()

# Which workspace each build container is working on, so an event it posts to
# /internal/build/event lands in that conversation's log.
_build_workspaces: dict = {}
expert_mode = "coding"  # "general" or "coding"
last_comfy_history_count = 0  # Track ComfyUI history count for automated pings

# --- EXPERT PARAMETERS (Thinking Modes) ---
PARAMS_GENERAL = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
}

# The model card's thinking-mode preset, unmodified. The server runs in thinking
# mode (--reasoning-format deepseek, reasoning_effort low), so thinking is the
# preset that applies here - not instruct (0.7/0.80/20, presence 1.5).
#
# temperature was 0.6, which is below BOTH of the card's presets. The same
# argument is made against the 0.3 that distill.py's sampling presets replaced:
# on this family a temperature far under the presets is a repetition-loop risk,
# and that is the shape of the failure seen in long passes. 0.6 is the same
# mistake with less of it. (Those presets now live in agent_config.json under
# `sampling._modes`; this dict is the expert chat's, and is unrelated to them.)
#
# repeat_penalty was 1.15, and two separate things were wrong with it:
#
#  1. The card specifies repetition_penalty=1.0 in BOTH modes and names
#     presence_penalty (0..2) as the lever for repetition instead. On a model
#     writing code a repetition penalty is worse than merely off-card - code
#     legitimately repeats tokens (indentation, closing braces, an identifier used
#     five times in a function) and penalising that damages syntax.
#  2. It was never reaching the model, while EXPERT_CONFIG was provider
#     "llamacpp": every dispatch goes through _adapt_body -> the OpenAI
#     translation, which forwarded exactly ("temperature", "top_p",
#     "presence_penalty", "frequency_penalty") and dropped the rest. Under the
#     vllm provider that is no longer true - see below.
#
# So 0.6 was live and its 1.15 mitigation was not: coding mode was carrying the
# repetition risk without the compensation that was supposed to offset it.
#
# top_k, min_p and repeat_penalty are LIVE under the vllm provider: _adapt_body
# forwards all three (repeat_penalty as vLLM's repetition_penalty). This is the
# widening that comment used to anticipate, and it cost nothing precisely because
# the values here were kept at the card's even while inert - the numbers in force
# did not move, only where they come from. Under llamacpp they were set on the
# command line and these keys were dropped; under vllm there is no command line
# to set them on, so this dict is now the only thing stating them.
#
# The rule that made that safe still applies: an off-card number parked in a slot
# that looks inert is a quality regression waiting for a provider switch to arm
# it. Keep these at the card's values.
PARAMS_CODING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

# =============================================================================
# PROVIDER MANAGEMENT
# =============================================================================
# Tracks managed llama-server subprocesses keyed by model name.
_managed_processes: dict[str, subprocess.Popen] = {}
# Locks to prevent multiple concurrent startups of the same llama-server.
_llamacpp_locks: dict[str, asyncio.Lock] = {}
# Events to signal when a llama-server is healthy and ready for requests.
_llamacpp_ready_events: dict[str, asyncio.Event] = {}
# Debounce timer for !build commands to prevent duplicate triggers from client retries.
_last_build_trigger_time = 0.0


def _resolve_config(model_name: str) -> dict:
    """Resolve a model name to its full provider configuration."""
    if model_name == EXPERT_MODEL:
        return EXPERT_CONFIG
    elif model_name == ROUTER_MODEL:
        return ROUTER_CONFIG
    # Fallback: assume Ollama on default port
    return {"model": model_name, "provider": "ollama", "base_url": "http://localhost:11434"}


def _is_ollama_provider(config: dict) -> bool:
    """Check if a model config uses the Ollama provider."""
    return config.get("provider", "ollama") == "ollama"


def _get_base_url(config: dict) -> str:
    """Get the API base URL from a model config."""
    return config.get("base_url", "http://localhost:11434")


def _is_vllm_provider(config: dict) -> bool:
    """Check if a model config uses the vLLM provider."""
    return config.get("provider", "ollama") == "vllm"


def _is_resident_provider(config: dict) -> bool:
    """
    True for providers whose model cannot be cheaply evicted and reloaded, so
    callers that free VRAM should leave them alone.

    vLLM WAS in this set, and is not any more: with --enable-sleep-mode the
    engine offloads its weights to CPU RAM on request. Measured on this box:
    /sleep took VRAM from 22,887 to 1,767 MiB and /wake_up came back in 2.6 s,
    against the ~3 minute cold start that made it resident in the first place.
    That is cheap enough that declining to evict it is now the wrong call - and
    it has to be evicted, because the build pipeline's Pass 3 runs an 18.2 GB
    Ollama model that cannot fit beside it.

    llamacpp stays: it is a managed subprocess that CAN be killed, but reloading
    is ~17 GB off disk, so the build pipeline is right to leave it resident.
    """
    return config.get("provider", "ollama") == "llamacpp"


def _auth_headers(url: str) -> dict:
    """
    Bearer token for backend calls that need one, selected by destination URL.

    Keyed on the URL rather than threaded through every call site as a config,
    because the agentic loop and the stream proxy are handed a target_url and no
    config at all. Setting a default header on http_client instead would send the
    vLLM key to Ollama, ComfyUI and SearXNG too.
    """
    if VLLM_API_KEY and url.startswith(_get_base_url(EXPERT_CONFIG)) and _is_vllm_provider(EXPERT_CONFIG):
        return {"Authorization": f"Bearer {VLLM_API_KEY}"}
    return {}


def _get_chat_url(config: dict, prefer_native: bool = False) -> str:
    """
    Get the full chat endpoint URL for a provider.
    Ollama supports both /api/chat (native) and /v1/chat/completions.
    All other providers use /v1/chat/completions exclusively.
    """
    base = _get_base_url(config)
    if _is_ollama_provider(config) and prefer_native:
        return f"{base}/api/chat"
    return f"{base}/v1/chat/completions"


def _adapt_body(body: dict, config: dict) -> dict:
    """
    Adapt an Ollama-format request body for the target provider.
    Ollama uses an 'options' dict; OpenAI-compatible providers use top-level params.
    Returns the body unchanged for Ollama, or a translated copy for others.
    """
    if _is_ollama_provider(config):
        return body

    adapted = {
        "model": body.get("model", config.get("model", "")),
        # Open WebUI sends tool calls in Ollama's shape on /api/chat, and an
        # OpenAI-compatible server rejects an object `arguments` with a 400.
        "messages": owui.openai_tool_calls(body.get("messages", [])),
        "stream": body.get("stream", True),
    }

    # Map Ollama `options` to top-level OpenAI parameters
    options = body.get("options", {})
    for key in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
        if key in options:
            adapted[key] = options[key]
    if "num_predict" in options:
        adapted["max_tokens"] = options["num_predict"]

    # top_k, min_p and repetition_penalty are not in the OpenAI schema, but vLLM
    # accepts all three as top-level sampling params. Forwarding them here is the
    # "widen the key tuple" case PARAMS_CODING's comment anticipates: those dicts
    # have carried card-correct values in inert slots specifically so that arming
    # them changes nothing about the sampling actually in force. It only changes
    # where it comes from - the dicts instead of a llama-server command line that
    # no longer exists under this provider.
    #
    # Gated to vLLM rather than to every non-Ollama provider: LM Studio rejects
    # unknown top-level fields, so widening this for all of them would trade a
    # silent drop for a 400.
    if _is_vllm_provider(config):
        for key in ("top_k", "min_p"):
            if key in options:
                adapted[key] = options[key]
        # The card and llama.cpp call this repeat_penalty; vLLM calls the same
        # knob repetition_penalty.
        if "repeat_penalty" in options:
            adapted["repetition_penalty"] = options["repeat_penalty"]

    if body.get("format") == "json":
        adapted["response_format"] = {"type": "json_object"}

    if "tools" in body:
        adapted["tools"] = body["tools"]

    return adapted


def _clip_text(text: str, limit: int, what: str) -> str:
    """
    Cut a string to a character budget, keeping both ends.

    Head and tail are both kept because the two things being clipped want
    opposite halves: a source file leads with imports and declarations, a build
    log ends with the error. The elision is stated inline so the model knows it
    is looking at an excerpt and can ask for the rest.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    omitted = len(text) - limit
    return (f"{text[:head]}\n\n"
            f"... [{omitted} characters of {what} elided to fit the context window; "
            f"request a specific region if you need it] ...\n\n"
            f"{text[-tail:]}")


def _history_budget_chars() -> int:
    """
    How much of the Expert's window the raw conversation may occupy.

    This used to be a flat 90000, a number with no relationship to EXPERT_CTX.
    It happened to be safe at 64k and would have become an overflow the moment
    the window was reduced - which is exactly the kind of change the context
    accounting invites. Derived here instead, so the two move together.

    HISTORY_BUDGET_FRACTION leaves the remainder for what the history does not
    include and the pruner never sees: the injected PROJECT_CONTEXT, the tool
    schemas, the tool results accumulated across a turn's hops, and the model's
    own reply.
    """
    return int(EXPERT_CTX * CHARS_PER_TOKEN_DENSE * HISTORY_BUDGET_FRACTION)


def _prune_messages(messages: list, max_chars: int = None) -> list:
    """
    In-place pruner that ensures the conversation remains below a safe threshold.
    Preserves the system message (first) and the most recent turns (last 4).
    """
    if max_chars is None:
        max_chars = _history_budget_chars()

    if not messages or len(messages) <= 5:
        return messages

    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if total_chars <= max_chars:
        return messages

    logger.info(f"[Safety Monitor] Pruning context: {total_chars} chars > {max_chars} limit.")
    
    # Keep system message and last 4 turns
    system_msg = messages[0] if messages[0].get("role") == "system" else None
    footer = messages[-4:]
    
    # Prune from the middle (starting after system message)
    middle = messages[1:-4] if system_msg else messages[:-4]
    
    # Simple strategy: Keep removing oldest middle messages until under limit
    while total_chars > max_chars and middle:
        removed = middle.pop(0)
        total_chars -= len(str(removed.get("content", "")))
    
    new_messages = []
    if system_msg:
        new_messages.append(system_msg)
    new_messages.extend(middle)
    new_messages.extend(footer)
    
    logger.info(f"[Safety Monitor] New context size: {sum(len(str(m.get('content', ''))) for m in new_messages)} chars.")
    return new_messages


def _docker_to_host_url(url: str) -> str:
    """Convert Docker container URLs to host-accessible URLs."""
    return url.replace("host.docker.internal", "localhost")


async def _provider_load(config: dict):
    """Ensure a model is loaded and ready for its provider."""
    provider = config.get("provider", "ollama")
    model = config.get("model", "")

    if provider == "ollama":
        return  # Ollama auto-loads on first request

    elif provider == "lmstudio":
        try:
            logger.info(f"LM Studio: Loading {model}...")
            proc = await asyncio.create_subprocess_exec(
                "lms", "load", model, "-y",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode == 0:
                logger.info(f"LM Studio: Loaded {model}")
            else:
                logger.warning(f"LM Studio: Load may have failed: {stderr.decode().strip()}")
        except FileNotFoundError:
            logger.error("LM Studio: 'lms' CLI not found. Install with: ~/.lmstudio/bin/lms bootstrap")
        except Exception as e:
            logger.error(f"LM Studio: Load error: {e}")

    elif provider == "llamacpp":
        await _start_llamacpp_server(config)

    elif provider == "vllm":
        await _await_vllm_ready(config)


async def _vllm_is_sleeping(base_url: str) -> Optional[bool]:
    """
    True/False from GET /is_sleeping, or None when the question cannot be
    answered - the endpoint is absent (sleep mode not enabled, or
    VLLM_SERVER_DEV_MODE unset) or the server did not respond.

    None is not False. A caller that cannot tell whether the engine is asleep
    must not assume it is awake; every use below treats None as "carry on
    without sleep-mode behaviour" rather than as a negative answer.
    """
    try:
        resp = await http_client.get(f"{base_url}/is_sleeping", timeout=5.0,
                                     headers=_auth_headers(base_url))
        if resp.status_code == 200:
            return bool(resp.json().get("is_sleeping"))
        # 404: the server is up but was started without --enable-sleep-mode.
        return None
    except Exception:
        return None


async def _vllm_sleep(config: dict) -> bool:
    """
    Offload the engine's weights to CPU RAM and drop its KV cache. Returns True
    if the engine is asleep afterwards.

    Level 1, not 2: level 2 discards the weights entirely and re-reads ~16 GB
    from disk on wake, which throws away the entire point. Level 1 keeps them in
    system RAM (75 GB on this box against ~16 GB of weights).

    This also discards the prefix cache, which is why nothing on the chat path
    calls it: at CTX=long a 112k-token document costs 251 s to re-prefill
    against 5.9 s cached. Sleeping belongs between build passes, not between
    conversation turns.
    """
    base_url = _get_base_url(config)
    model = config.get("model", "")
    try:
        resp = await http_client.post(f"{base_url}/sleep?level=1", timeout=120.0,
                                      headers=_auth_headers(base_url))
        if resp.status_code != 200:
            logger.warning(
                f"vLLM: /sleep returned HTTP {resp.status_code} for {model}. VRAM was "
                f"NOT released. If this is a 404 the server was started without "
                f"--enable-sleep-mode (add it to SERVE_ARGS and set VLLM_SERVER_DEV_MODE=1 in "
                f"HyperQwen/qwen4/.env)."
            )
            return False
        # Trust the endpoint's own state rather than the 200: the sleep call is
        # asynchronous inside the engine.
        for _ in range(20):
            await asyncio.sleep(0.5)
            if await _vllm_is_sleeping(base_url):
                logger.info(f"vLLM: {model} is asleep; its VRAM is released.")
                return True
        logger.warning(f"vLLM: /sleep accepted but {model} did not report asleep.")
        return False
    except Exception as e:
        logger.warning(f"vLLM: sleep failed for {model}: {e}")
        return False


async def _vllm_wake(config: dict) -> bool:
    """Bring a sleeping engine back. ~2.6 s measured; the caller still waits on health."""
    base_url = _get_base_url(config)
    model = config.get("model", "")
    try:
        started = time.monotonic()
        resp = await http_client.post(f"{base_url}/wake_up", timeout=300.0,
                                      headers=_auth_headers(base_url))
        if resp.status_code != 200:
            logger.error(f"vLLM: /wake_up returned HTTP {resp.status_code} for {model}.")
            return False
        logger.info(f"vLLM: woke {model} in {time.monotonic() - started:.1f}s.")
        return True
    except Exception as e:
        logger.error(f"vLLM: wake failed for {model}: {e}")
        return False


async def _await_vllm_ready(config: dict):
    """
    Wait for an externally-managed vLLM server to answer /health.

    This never starts anything. If the container is not up, the wait is pointless
    and the error should say so plainly rather than making every request hang for
    VLLM_READY_TIMEOUT - so a connection refusal fails fast, while an HTTP error
    (the server is there, still loading weights) is what we actually wait through.

    Health is necessary but NOT sufficient: a sleeping engine answers /health with
    200 (verified on this box). Waiting on health alone would hand requests to an
    engine with no weights on the GPU, so a sleeping engine is woken first.
    """
    base_url = _get_base_url(config)
    model = config.get("model", "")
    deadline = time.time() + VLLM_READY_TIMEOUT
    logged_wait = False

    while True:
        try:
            resp = await http_client.get(f"{base_url}/health", timeout=5.0)
            if resp.status_code == 200:
                # 200 does not mean servable - check for sleep before returning.
                # None means the endpoint is absent (sleep mode off), in which
                # case the engine cannot be asleep and health is the whole answer.
                if await _vllm_is_sleeping(base_url) is True:
                    logger.info(f"vLLM: {model} is asleep; waking it.")
                    if not await _vllm_wake(config):
                        raise RuntimeError(f"vLLM asleep and wake failed at {base_url}")
                    continue
                if logged_wait:
                    logger.info(f"vLLM: {model} is ready at {base_url}.")
                return
            if not logged_wait:
                logger.info(f"vLLM: {base_url} is up but not ready "
                            f"(HTTP {resp.status_code}); waiting for weights to load.")
                logged_wait = True
        except Exception as e:
            # Nothing listening. No amount of waiting fixes that from here.
            logger.error(
                f"vLLM: no server at {base_url} ({e}). This provider is resident and "
                f"externally managed - start it with: "
                f"cd ../HyperQwen/qwen4 && docker compose up -d"
            )
            raise RuntimeError(f"vLLM backend unreachable at {base_url}") from e

        if time.time() >= deadline:
            logger.error(f"vLLM: {base_url} still not ready after {VLLM_READY_TIMEOUT:.0f}s.")
            raise RuntimeError(f"vLLM backend not ready at {base_url}")
        await asyncio.sleep(VLLM_HEALTH_INTERVAL)


async def _start_llamacpp_server(config: dict):
    """Start a managed llama-server process and wait for readiness."""
    model = config.get("model", "")
    if not model:
        return

    # Ensure state exists for this model
    if model not in _llamacpp_locks:
        _llamacpp_locks[model] = asyncio.Lock()
    if model not in _llamacpp_ready_events:
        _llamacpp_ready_events[model] = asyncio.Event()

    # Get the ready event early
    ready_event = _llamacpp_ready_events[model]

    async with _llamacpp_locks[model]:
        # Check if already running or starting
        if model in _managed_processes:
            proc = _managed_processes[model]
            if proc.poll() is None:
                # Still alive. Is it ready?
                if ready_event.is_set():
                    logger.info(f"llama.cpp: {model} is already running and ready.")
                    return
                else:
                    logger.info(f"llama.cpp: {model} is already starting. Waiting for readiness...")
            else:
                logger.info(f"llama.cpp: Previous process for {model} died. Restarting...")
                del _managed_processes[model]
                ready_event.clear()

        # Parse config for startup
        base_url = config.get("base_url", "http://localhost:8081")
        # `or`, not a .get default: distill.py normalises a config entry with no
        # "args" into an explicit "args": [] (see _resolve_model_config), and that
        # empty list is POSTed to /internal/model/load. A .get default never fires
        # for a key that is present, so every pipeline pass started without the KV
        # quantisation in LLAMACPP_DEFAULT_ARGS and OOMed at LLAMACPP_SERVER_CTX.
        # Harmless at 64k, where f16 KV still fit. An explicitly empty args list is
        # not a supported way to opt out of the floor those defaults represent.
        extra_args = list(config.get("args") or LLAMACPP_DEFAULT_ARGS)
        binary = config.get("binary_path", LLAMACPP_BINARY)

        # Parse host/port from base_url
        parsed = urlparse(base_url)
        port = str(parsed.port or 8081)
        # Force bind to 0.0.0.0 so Docker containers (like cline-builder) can connect
        # via host.docker.internal, otherwise 127.0.0.1 blocks them.
        host = "0.0.0.0"

        # Context window. One server serves both distill and the Cline agent, so
        # the largest requirement decides - a caller asking for less must not
        # shrink the window out from under the other. distill sends
        # ctx_size=CONTEXT_WINDOW (64k) on its preload; honouring that literally
        # would start the server at 64k and put the agent straight back into the
        # wall this constant exists to clear.
        ctx_size = str(max(int(config.get("ctx_size", EXPERT_CTX)), LLAMACPP_SERVER_CTX))

        # Context rotation: llama-server natively supports sliding window truncation
        # Set to 0.7 to give massive breathing room and reduce rotation frequency.
        # Disable similarity matching to force linear slot persistence.
        # truncate_args = [
        #     "--chat-truncate", 
        #     "--chat-truncate-max-keep", "0.7",
        #     "--slot-prompt-similarity", "0.95",
        #     "--batch-size", "1024",
        #     "--ubatch-size", "1024"
        # ]
        # Reasoning channel: pin to 'deepseek' instead of leaving it on 'auto'.
        # 'auto' lets the template decide where thoughts land, so a client reading
        # delta.content can silently receive nothing while the model generates
        # normally. 'deepseek' guarantees thoughts arrive in delta.reasoning_content.
        # (Note: --reasoning-preserve is unrelated - it keeps traces in full history,
        #  which only inflates context for the multi-turn agent.)
        truncate_args = [
            # --context-shift was here and did nothing for the failure it looked
            # like insurance against. Measured: a request whose PROMPT exceeds
            # the window is rejected outright with HTTP 400
            # exceed_context_size_error, shift or no shift - it only ever applied
            # to generation overrunning the window. Leaving it in advertised a
            # protection that was not there.
            "--slot-prompt-similarity", "0.95",
            "--reasoning-format", "deepseek",
            # -ngl defaults to 'auto', which silently spills layers to system RAM
            # when the KV cache leaves no room. That degrades generation to PCIe
            # speed while prompt eval still looks fine. 'all' fails loudly instead.
            "-ngl", "all",
            # The vision projector (mmproj-BF16.gguf, 931 MB) is pulled in
            # automatically by -hf. The Expert is text-only, so skip it.
            "--no-mmproj",
            # Reasoning effort. The model's own template defaults
            # reasoning_effort to 'xhigh' whenever thinking is on, and the Cline
            # build agent sends no chat_template_kwargs at all - so the agent ran
            # at maximum effort with no output bound and burned a whole 64k slot
            # on one turn (n_decoded=36937) before llama.cpp ended it on 'length'.
            # This is the server-side default for clients that cannot set it;
            # distill.py sends its own per-pass value, which overrides this.
            # Only 'xhigh', 'medium' and 'low' are accepted ('high' aliases to
            # 'xhigh'); anything else - including the 'none' the vendor docs
            # list - hits raise_exception in the template and fails the request.
            "--chat-template-kwargs", '{"reasoning_effort":"low"}',
            # Never carry a thinking trace into the next turn. The flag defaults
            # to the template default and this template declares no
            # 'supports_preserve_reasoning', so this is belt-and-braces - but it
            # states the intent, and preserved traces would inflate the agent's
            # context exactly where it is already tightest.
            "--no-reasoning-preserve",
        ]
        # Sampling for the Cline build agent. llama.cpp's own defaults (temp 0.80,
        # top-k 40, min-p 0.05) are not the model card's, and the agent sends no
        # sampler settings at all, so without these it inherits the wrong ones for
        # every build turn. Read from agent_config.json's `sampling.cline_startup`
        # so the agent's parameters live beside every other phase's rather than
        # being the one set buried in a launch line. Server-side defaults only:
        # distill.py sends its own per-pass values, which override these.
        truncate_args += _cline_startup_sampling_args()
        # Batch sizes and speculative decoding, from agent_config.json's `server`
        # block. These used to be a hardcoded 1024/1024 above and a commented-out
        # "--spec-type", "draft-mtp" here; both are server properties with no
        # per-request equivalent, so they belong beside the sampling defaults
        # rather than buried in a launch line.
        truncate_args += _server_tuning_args()

        # Build command: detect HuggingFace repo vs local path
        if "/" in model and not os.path.exists(model):
            cmd = [binary, "serve", "-hf", model, "--host", host, "--port", port, "-c", ctx_size, "-np", "1"] + truncate_args + extra_args
        else:
            cmd = [binary, "serve", "-m", model, "--host", host, "--port", port, "-c", ctx_size, "-np", "1"] + truncate_args + extra_args

        if model not in _managed_processes:
            logger.info(f"llama.cpp: Starting: {' '.join(cmd)}")
            ready_event.clear()
            
            # Force Flash Attention ON to save VRAM and improve speed at 128k context
            env = os.environ.copy()
            env["LLAMA_ARG_FLASH_ATTN"] = "on"

            # Pin to the 3090. The box also has a GTX 1650 driving the desktop,
            # and ggml's default split-mode=layer spreads across EVERY visible
            # CUDA device - so layers and a KV shard landed on a 4GB card that
            # gnome-shell, Xwayland and the browser are already using. Open
            # WebUI in a tab was enough to take it over the line:
            #   allocating 272.00 MiB on device 1: cudaMalloc failed: out of memory
            #   failed to allocate buffer for kv cache
            # and -ngl all (below) correctly refuses to paper over it by
            # spilling to RAM, so the server dies during startup instead.
            #
            # By UUID, not index: the 1650 was added to an existing single-GPU
            # box, and enumeration order is not a stable thing to depend on.
            # This is GPU 0, the RTX 3090. If the card is ever replaced, this
            # value must be updated - a stale UUID exposes no GPU at all, which
            # -ngl all will fail loudly on rather than run slowly.
            env["CUDA_VISIBLE_DEVICES"] = GPU_3090_UUID

            env["HF_HUB_CACHE"] = "/data/llama"
            
            log_file = open("llama-server.log", "a")
            proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            _managed_processes[model] = proc
            
            # Start background health-check task
            asyncio.create_task(_poll_llamacpp_health(model, base_url, ready_event))

    # Wait for the background task to signal readiness
    # This happens OUTSIDE the lock, so other requests can enter and 'wait' for the same event
    try:
        await asyncio.wait_for(ready_event.wait(), timeout=LLAMACPP_STARTUP_TIMEOUT)
        logger.info(f"llama.cpp: {model} is confirmed ready.")
    except asyncio.TimeoutError:
        logger.error(f"llama.cpp: Timeout waiting for {model} readiness "
                     f"({LLAMACPP_STARTUP_TIMEOUT:.0f}s).")
        # Tear the half-started process down rather than orphaning it.
        #
        # Two reasons. It latches: the entry stays in _managed_processes with
        # poll() is None and the event unset, so the next attempt takes the
        # "already starting, waiting for readiness" branch and waits out the
        # whole timeout again against a poll task that has already exited.
        # And SIGTERM lets the server flush its stdio - the process that timed
        # out at 15:24 wrote NOTHING to llama-server.log, because the eventual
        # SIGKILL took its buffered startup log with it and left the one
        # question that mattered (what was it doing for two minutes?)
        # unanswerable.
        await _stop_llamacpp_server({"model": model})
        raise Exception(f"Model startup timed out after {LLAMACPP_STARTUP_TIMEOUT:.0f}s: {model}")


async def _poll_llamacpp_health(model: str, base_url: str, ready_event: asyncio.Event):
    """Background task to poll a model's health and signal readiness."""
    deadline = time.time() + LLAMACPP_STARTUP_TIMEOUT
    while time.time() < deadline:
        # Verify the process is still running
        if model in _managed_processes:
            proc = _managed_processes[model]
            if proc.poll() is not None:
                logger.error(f"llama.cpp: Process for {model} died during startup (code {proc.returncode})")
                return

        try:
            resp = await http_client.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                logger.info(f"llama.cpp: Background health-check passed for {model}")
                ready_event.set()
                return
        except Exception:
            pass
        await asyncio.sleep(2.0)
    
    logger.error(f"llama.cpp: Background health-check TIMED OUT for {model}")


async def _stop_llamacpp_server(config: dict):
    """Stop a managed llama-server process and free its resources."""
    model = config.get("model", "")
    if model in _managed_processes:
        proc = _managed_processes[model]
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            logger.info(f"llama.cpp: Stopped {model}")
        del _managed_processes[model]


# --- LIFESPAN ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages the application lifecycle, initializing and closing the HTTP client."""
    global http_client, last_comfy_history_count
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(700.0, connect=10.0))
    logger.info("HTTP client initialized.")

    # Synchronize initial ComfyUI history state
    last_comfy_history_count = await get_comfy_history_count()

    # Start periodic background cleanup
    cleanup_task = asyncio.create_task(periodic_cleanup())

    # Pull requests waiting on CI outlive the process that opened them.
    try:
        _resume_ci_gate()
    except Exception as e:
        logger.error(f"[CI Gate] Could not resume: {e}")
    # So does documentation still owed for a merge.
    for workspace in docs_writer.pending_workspaces("conversations"):
        _start_docs_if_due(workspace)

    yield
    cleanup_task.cancel()
    await http_client.aclose()
    logger.info("HTTP client closed.")


app = FastAPI(title="Bob: AI Workspace Orchestrator", lifespan=lifespan)

# =============================================================================
# VRAM MANAGEMENT
# =============================================================================

# The sampling parameters the Cline build agent runs under, as llama-server
# flags. Its phase is `cline_startup` in agent_config.json - the one phase whose
# sampling cannot be sent per request, because Cline speaks plain
# openai-compatible and sends no sampler settings, so the server has to carry it.
#
# Read fresh at launch, like _get_first_pass_model(), and degraded to the card's
# thinking preset rather than raised on: a malformed sampling block should not
# stop a model loading, and the values it would have supplied are the ones the
# fallback already holds.
CLINE_STARTUP_SAMPLING_DEFAULTS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
# Config name -> llama-server flag. The card calls it repetition_penalty; the
# server calls the same knob --repeat-penalty.
_SAMPLING_FLAGS = {
    "temperature": "--temp",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "min_p": "--min-p",
    "presence_penalty": "--presence-penalty",
    "repetition_penalty": "--repeat-penalty",
}


def _cline_startup_sampling_args() -> list[str]:
    """llama-server sampling flags for the Cline build agent's phase."""
    params = dict(CLINE_STARTUP_SAMPLING_DEFAULTS)
    path = os.environ.get("AGENT_CONFIG_PATH", "cline-builder/agent_config.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            block = json.load(f).get("sampling") or {}
        modes = block.get("_modes") or {}
        entry = block.get("cline_startup") or {}
        params.update(modes.get(entry.get("mode", "thinking"), {}))
        params.update({k: v for k, v in entry.items()
                       if k in CLINE_STARTUP_SAMPLING_DEFAULTS})
    except Exception as e:
        logger.warning(
            f"Could not read sampling.cline_startup from {path}: {e}. "
            f"Using the model card's thinking preset."
        )
        params = dict(CLINE_STARTUP_SAMPLING_DEFAULTS)

    args = []
    for name, flag in _SAMPLING_FLAGS.items():
        value = params.get(name, CLINE_STARTUP_SAMPLING_DEFAULTS[name])
        args += [flag, str(int(value)) if name == "top_k" else f"{float(value):g}"]
    logger.info(f"llama.cpp: Cline sampling defaults {' '.join(args)}")
    return args


# Server-process tuning, read from agent_config.json's `server` block. Same
# reasoning as the sampling defaults above: batch sizes and speculative decoding
# have no per-request equivalent, so the server has to carry them, and the config
# file is a better home for a tunable than a literal in the spawn line.
#
# The speculative values are the interesting half, and they default to off. See
# the `_speculative_help` in agent_config.json for the measured numbers; the short
# version is that draft-mtp adds no weights but its draft context allocates a
# second ~1120 MiB compute buffer and inherits the target window, which does not
# fit at LLAMACPP_SERVER_CTX 163840. Lowering ubatch_size does not rescue it
# (1120 -> 880 MiB, mostly fixed cost); lowering the window is the only lever, and
# that trades against the reason 163840 was chosen. Turning this on is a two-part
# change or it is a startup crash.
LLAMACPP_SERVER_TUNING_DEFAULTS = {
    "batch_size": 2048,
    "ubatch_size": 1024,
}
LLAMACPP_SPECULATIVE_DEFAULTS = {
    "type": "draft-mtp",
    "n_max": 4,
    "p_min": 0.75,
    "draft_cache_type_k": "q4_0",
    "draft_cache_type_v": "q4_0",
}
_SERVER_FLAGS = {
    "batch_size": "--batch-size",
    "ubatch_size": "--ubatch-size",
}
# Applied only when the drafter is on. Passing them alongside --spec-type none
# would parse fine but advertises tuning for something that is not running.
_SPECULATIVE_FLAGS = {
    "n_max": "--spec-draft-n-max",
    "p_min": "--spec-draft-p-min",
    "draft_cache_type_k": "--spec-draft-type-k",
    "draft_cache_type_v": "--spec-draft-type-v",
}


def _server_tuning_args() -> list[str]:
    """llama-server batch and speculative-decoding flags from agent_config.json."""
    batching = dict(LLAMACPP_SERVER_TUNING_DEFAULTS)
    speculative = dict(LLAMACPP_SPECULATIVE_DEFAULTS)
    path = os.environ.get("AGENT_CONFIG_PATH", "cline-builder/agent_config.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            block = json.load(f).get("server") or {}
        batching.update({k: v for k, v in block.items() if k in batching})
        speculative.update({k: v for k, v in (block.get("speculative") or {}).items()
                            if k in speculative})
        unknown = [k for k in block
                   if not k.startswith("_") and k not in batching and k != "speculative"]
        if unknown:
            logger.warning(f"llama.cpp: ignoring unknown server tuning keys: {unknown}")
    except Exception as e:
        logger.warning(
            f"Could not read `server` from {path}: {e}. Using built-in tuning."
        )
        batching = dict(LLAMACPP_SERVER_TUNING_DEFAULTS)
        speculative = dict(LLAMACPP_SPECULATIVE_DEFAULTS)

    args = []
    for name, flag in _SERVER_FLAGS.items():
        args += [flag, str(int(batching[name]))]

    spec_type = str(speculative["type"])
    args += ["--spec-type", spec_type]
    if spec_type != "none":
        for name, flag in _SPECULATIVE_FLAGS.items():
            value = speculative[name]
            args += [flag, f"{float(value):g}" if name == "p_min"
                     else str(int(value)) if name == "n_max" else str(value)]

    logger.info(f"llama.cpp: server tuning {' '.join(args)}")
    return args


def _get_first_pass_model() -> Optional[str]:
    """
    Which model the build pipeline's first distillation pass will ask for.

    Read fresh each time rather than cached, so editing agent_config.json does not
    require an orchestrator restart. Returns None if the config cannot be read, in
    which case callers should fall back to their previous unload behaviour.
    """
    path = os.environ.get("AGENT_CONFIG_PATH", "cline-builder/agent_config.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            models = json.load(f).get("models", {})
        entry = models.get("architect")
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            return entry.get("model")
    except Exception as e:
        logger.warning(f"Could not read first-pass model from {path}: {e}")
    return None


async def get_loaded_models() -> list[str]:
    """Queries all configured providers to identify models currently in VRAM."""
    loaded = []
    checked_ollama_urls = set()

    for cfg in [EXPERT_CONFIG, ROUTER_CONFIG]:
        provider = cfg.get("provider", "ollama")
        base_url = _get_base_url(cfg)

        if provider == "ollama" and base_url not in checked_ollama_urls:
            checked_ollama_urls.add(base_url)
            try:
                resp = await http_client.get(f"{base_url}/api/ps", timeout=2.0)
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    loaded.extend([m.get("name", "") for m in models])
            except Exception:
                pass

        elif provider == "lmstudio":
            try:
                proc = await asyncio.create_subprocess_exec(
                    "lms", "ps",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                )
                stdout, _ = await proc.communicate()
                if cfg["model"] in stdout.decode():
                    loaded.append(cfg["model"])
            except Exception:
                pass

        elif provider == "vllm":
            # Reachable is not the same as loaded: a sleeping engine still answers
            # /health 200 while holding no weights on the GPU. Callers use this list
            # to decide what to evict, so reporting a sleeping engine as loaded would
            # send them chasing VRAM that is already free.
            try:
                resp = await http_client.get(f"{base_url}/health", timeout=2.0,
                                             headers=_auth_headers(base_url))
                if resp.status_code == 200 and not await _vllm_is_sleeping(base_url):
                    loaded.append(cfg["model"])
            except Exception:
                pass

    # Check managed llama.cpp processes
    for model_name, proc in list(_managed_processes.items()):
        if proc.poll() is None:
            loaded.append(model_name)
        else:
            del _managed_processes[model_name]

    return loaded

async def force_unload(model_name: str):
    """
    Unloads a model using the appropriate provider method.
    Resolves the provider from the model name automatically.
    """
    config = _resolve_config(model_name)
    provider = config.get("provider", "ollama")
    base_url = _get_base_url(config)

    try:
        if provider == "ollama":
            logger.info(f"Unloading model (Ollama): {model_name}")
            await http_client.post(
                f"{base_url}/api/generate",
                json={"model": model_name, "keep_alive": 0},
                timeout=5.0
            )
        elif provider == "lmstudio":
            logger.info(f"Unloading model (LM Studio): {model_name}")
            proc = await asyncio.create_subprocess_exec(
                "lms", "unload", model_name,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            await proc.communicate()
        elif provider == "llamacpp":
            logger.info(f"Unloading model (llama.cpp): {model_name}")
            await _stop_llamacpp_server(config)
        elif provider == "vllm":
            # Sleep, not stop: the container is not this process's to stop, but the
            # engine will offload its weights to CPU RAM on request and come back in
            # ~2.6 s. Best-effort like every other branch here - a server without
            # sleep mode enabled logs and carries on rather than failing the caller.
            logger.info(f"Unloading model (vLLM sleep): {model_name}")
            await _vllm_sleep(config)
    except Exception as e:
        logger.warning(f"Failed to unload {model_name}: {e}")

async def verified_unload(model_name: str, max_wait: float = 3.0):
    """
    Attempts to unload a model and verifies its removal through short polling.
    For non-Ollama providers, unloads directly without polling.
    """
    config = _resolve_config(model_name)
    provider = config.get("provider", "ollama")

    if provider == "ollama":
        base_url = _get_base_url(config)
        # Check if currently loaded
        try:
            resp = await http_client.get(f"{base_url}/api/ps", timeout=2.0)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                names = [m.get("name", "") for m in models]
                if not any(model_name in m for m in names):
                    return True
        except Exception:
            pass

        await force_unload(model_name)

        # Poll for removal
        deadline = time.time() + max_wait
        while time.time() < deadline:
            await asyncio.sleep(0.4)
            try:
                resp = await http_client.get(f"{base_url}/api/ps", timeout=2.0)
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    names = [m.get("name", "") for m in models]
                    if not any(model_name in m for m in names):
                        return True
            except Exception:
                pass

        logger.warning(f"{model_name} persistent in VRAM after {max_wait}s; continuing.")
        return False
    else:
        # Non-Ollama: unload and trust it worked
        await force_unload(model_name)
        await asyncio.sleep(0.5)
        return True


async def sweep_vram_for_expert():
    """
    Ensures the Router model is removed before loading the Expert model.
    This prevents VRAM fragmentation and avoids offloading to slower system RAM.

    No-op once the Router is pinned to CPU: it holds no VRAM to reclaim, so the
    unload would free nothing and throw away a warm model that costs 2.7-3.0s to
    load again - the exact per-call price ROUTER_ON_CPU exists to stop paying.
    """
    if ROUTER_ON_CPU:
        return
    loaded = await get_loaded_models()
    if any(ROUTER_MODEL in m for m in loaded):
        logger.info("Sweeping VRAM for Expert model load.")
        await verified_unload(ROUTER_MODEL)

async def free_comfyui():
    """Immediately signals ComfyUI to clear models and release system/video memory."""
    try:
        await http_client.post(
            f"{COMFYUI_URL}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=3.0
        )
    except Exception:
        pass


async def periodic_cleanup():
    """
    Background loop that periodically sweeps memory if the system is idle.
    Runs every 5 minutes. Also releases the expert when it has been idle long
    enough: llama-server is stopped when the warm timer expires (mirroring
    Ollama's native keep_alive), and a vLLM engine is put to sleep after a
    further VLLM_SLEEP_AFTER_IDLE - see that constant for why the two providers
    do not share one deadline.
    """
    while True:
        try:
            await asyncio.sleep(300)  # 5 minute interval
            if not await is_comfy_active() and not gpu_lock.locked():
                logger.info("Periodic idle cleanup triggered.")
                await free_comfyui()

                # Release the expert once it has been idle long enough.
                #
                # A live build is the one user of the engine this process cannot
                # observe, so ask the registry before believing either timer.
                if _live_builds:
                    logger.info(
                        f"Expert idle timers held: {len(_live_builds)} build(s) live "
                        f"({', '.join(sorted(_live_builds))})."
                    )
                elif not vram_locked and time.time() > expert_warm_until:
                    expert_config = _resolve_config(EXPERT_MODEL)
                    provider = expert_config.get("provider", "ollama")

                    if provider == "llamacpp" and EXPERT_MODEL in _managed_processes:
                        proc = _managed_processes[EXPERT_MODEL]
                        if proc.poll() is None:
                            logger.info(f"Expert warm period expired. Auto-stopping llama-server for {EXPERT_MODEL}.")
                            await _stop_llamacpp_server(expert_config)

                    elif provider == "vllm" and VLLM_SLEEP_AFTER_IDLE > 0:
                        # The second timer. expert_warm_until is already in the
                        # past here, so this is the extra grace on top of it.
                        # A cleared deadline means "not warm", not "idle since
                        # the epoch" - fall back to the last real use.
                        idle_since = expert_warm_until or expert_last_used
                        if time.time() > idle_since + VLLM_SLEEP_AFTER_IDLE:
                            base_url = _get_base_url(expert_config)
                            # is-None means we cannot tell (sleep mode off, or the
                            # server is gone). Only sleep on a definite False - never
                            # act on an unknown, and never re-sleep a sleeping engine.
                            if await _vllm_is_sleeping(base_url) is False:
                                idle_min = (time.time() - idle_since) / 60.0
                                logger.info(
                                    f"Expert idle past its sleep grace. Sleeping vLLM "
                                    f"{EXPERT_MODEL} to release VRAM "
                                    f"(~{idle_min:.0f} min idle)."
                                )
                                await _vllm_sleep(expert_config)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Cleanup Task Error: {e}")
            await asyncio.sleep(60)  # Wait before retry on error


async def is_comfy_active() -> bool:
    """Checks the ComfyUI queue for active or pending generation jobs."""
    try:
        resp = await http_client.get(f"{COMFYUI_URL}/queue", timeout=2.0)
        if resp.status_code == 200:
            data = resp.json()
            return len(data.get("queue_running", [])) > 0 or len(data.get("queue_pending", [])) > 0
    except Exception:
        pass
    return False

async def get_comfy_history_count() -> int:
    """Retrieves the total number of completed prompts from the ComfyUI history."""
    try:
        resp = await http_client.get(f"{COMFYUI_URL}/history", timeout=2.0)
        if resp.status_code == 200:
            return len(resp.json())
    except Exception:
        pass
    return 0

# =============================================================================
# TRIAGE
# =============================================================================

async def analyze_request(messages: list) -> dict:
    """
    Performs request triage using the Router model to determine task complexity.
    Routes complex logic or coding tasks to the Expert model.
    """
    recent_msgs = [m for m in messages if m.get("role") == "user"][-2:]
    context_text = "\n".join([m.get("content", "") for m in recent_msgs])

    system_msg = (
        "You are the Triage AI for a workspace. Read the user's prompt and evaluate it. "
        "The 'Expert' AI is incredibly busy and expensive. You must only call the Expert if "
        "the complexity is above 6 (e.g., coding, deep logic, advanced math). "
        "Complexity 1-4: Small talk, greetings, simple facts. "
        "Complexity 5-10: Deep logic, advanced math, structural coding. "
        "Guess if the user will need follow-up questions to solve this task (true/false). "
        "Also determine if this is a 'coding' task (True if involves writing code, debugging, or technical WebDev logic). "
        "and if it requires a tool (True if it needs web search). "
        "Respond ONLY in pure JSON format: {\"complexity\": <int>, \"expect_followups\": <bool>, \"requires_tool\": <bool>, \"is_coding\": <bool>}"
    )

    router_config = _resolve_config(ROUTER_MODEL)

    if _is_ollama_provider(router_config):
        payload = {
            "model": ROUTER_MODEL,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": context_text[:1000]}
            ],
            "stream": False,
            "keep_alive": ROUTER_KEEP_ALIVE,
            "options": _router_options(num_ctx=2048, num_predict=ROUTER_BACKGROUND_MAX_TOKENS)
        }
        url = f"{_get_base_url(router_config)}/api/chat"
    else:
        payload = {
            "model": ROUTER_MODEL,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": context_text[:1000]}
            ],
            "stream": False,
            "temperature": 0.0,
        }
        url = f"{_get_base_url(router_config)}/v1/chat/completions"

    started = time.monotonic()
    try:
        await _provider_load(router_config)
        resp = await http_client.post(url, json=payload, timeout=10.0,
                                      headers=_auth_headers(url))
        if resp.status_code == 200:
            resp_data = resp.json()
            if _is_ollama_provider(router_config):
                content = resp_data.get("message", {}).get("content", "{}")
            else:
                content = resp_data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
            tracer.triage(context_text[:1000], content.strip(), time.monotonic() - started)
            data = json.loads(content)
            return {
                "complexity": int(data.get("complexity", 1)),
                "followups": bool(data.get("expect_followups", False)),
                "requires_tool": bool(data.get("requires_tool", False)),
                "is_coding": bool(data.get("is_coding", False))
            }
    except Exception as e:
        logger.warning(f"Router network/parsing error: {e}")
        tracer.error(f"triage failed ({e}) — defaulting to complexity 1")

    return {"complexity": 1, "followups": False, "requires_tool": False, "is_coding": False}

# =============================================================================
# STREAMING
# =============================================================================

async def stream_proxy(url: str, body: dict, lock: asyncio.Lock,
                       is_native: bool = False, backend_is_ollama: bool = True,
                       request_headers: dict = {}, turn_id: str = "",
                       max_seconds: float = 0.0):
    """
    Proxies a streaming response from the backend AI model while managing VRAM locks.
    Handles format translation between Ollama and OpenAI-compatible backends/clients.

    Args:
        is_native: True if the CLIENT expects Ollama-native format.
        backend_is_ollama: True if the BACKEND sends Ollama-native format.
        request_headers: Headers from the initial request (for X-No-Scrub).
        turn_id: Trace id captured in the request handler, rebound here because the
                 generator body may run outside the handler's context.
        max_seconds: Total wall-clock budget for the stream; 0 disables it. Checked
                 per line, so it also ends a stream that never stops emitting.
    """
    lock_released = False
    turn_throughput = 0  # Character counter to detect infinite reasoning loops

    tracer.bind_turn(turn_id)
    stream_started = time.monotonic()
    traced_text = []      # Raw model output, captured pre-scrub
    traced_thinking = []
    first_token_at = None

    def _release():
        nonlocal lock_released
        if not lock_released:
            lock_released = True
            try:
                lock.release()
            except RuntimeError:
                pass

    # Backend sends native Ollama line-JSON only when both backend is Ollama AND
    # the URL targets /api/chat (indicated by the client requesting native format).
    backend_sends_native = backend_is_ollama and is_native

    try:
        async with http_client.stream("POST", url, json=body, timeout=700.0,
                                      headers=_auth_headers(url)) as resp:
            if resp.status_code != 200:
                error_body = ""
                async for chunk in resp.aiter_bytes():
                    error_body += chunk.decode("utf-8", errors="ignore")
                error_msg = error_body[:200].strip() or "Backend unavailable"
                logger.error(f"Backend error ({resp.status_code}): {error_body[:500]}")
                if is_native:
                    yield f'{json.dumps({"model": "Bob", "message": {"role": "assistant", "content": f"⚠️ {error_msg}"}, "done": True})}\n'.encode('utf-8')
                else:
                    err_chunk = {"id": "chatcmpl-Bob", "object": "chat.completion.chunk", "model": "Bob",
                                  "choices": [{"index": 0, "delta": {"content": f"⚠️ {error_msg}"}, "finish_reason": "stop"}]}
                    yield f"data: {json.dumps(err_chunk)}\n\n".encode('utf-8')
                    yield b"data: [DONE]\n\n"
                return

            line_iter = resp.aiter_lines().__aiter__()
            
            # Check if scrubbing is disabled via header
            scrub_disabled = request_headers.get("X-No-Scrub", "false").lower() == "true"
            
            # Non-destructive heartbeat logic
            next_line_task = asyncio.create_task(line_iter.__anext__())
            
            # Syntax Scrubber state
            content_buffer = ""
            lookahead_buffer = "" # For split-chunk tag reconstruction
            in_tool_tag = False
            in_progress_block = False
            active_tag_name = ""
            seen_openers = set() # Track starting tags to prevent dangling closures
            
            while True:
                if max_seconds and time.monotonic() - stream_started > max_seconds:
                    logger.error(f"Stream exceeded its {max_seconds:.0f}s budget; cutting it off.")
                    next_line_task.cancel()
                    break
                try:
                    # Wait for next line or heartbeat timeout (60s)
                    done, _ = await asyncio.wait(
                        [next_line_task],
                        timeout=60.0,
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    
                    if next_line_task not in done:
                        # Timeout! Send keeping-alive pulse
                        yield b": heartbeat\n\n"
                        continue
                    
                    # Task is done, get the line
                    try:
                        line = next_line_task.result()
                        # Prepare the next line task immediately
                        next_line_task = asyncio.create_task(line_iter.__anext__())
                    except StopAsyncIteration:
                        break
                    
                    if not line:
                        continue
                except Exception as e:
                    logger.error(f"Iterator error: {e}")
                    break

                if backend_sends_native:
                    # Path 1: Ollama backend -> Native client (direct proxy)
                    try:
                        data = json.loads(line)
                        data["model"] = "Bob"
                        _m = data.get("message", {})
                        if _m.get("content"):
                            first_token_at = first_token_at or time.monotonic()
                            traced_text.append(_m["content"])
                        if _m.get("thinking"):
                            first_token_at = first_token_at or time.monotonic()
                            traced_thinking.append(_m["thinking"])
                        yield f"{json.dumps(data)}\n".encode('utf-8')
                    except Exception:
                        yield f"{line}\n".encode('utf-8')
                else:
                    # Backend sends OpenAI SSE format (data: {json})
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        if is_native:
                            yield f'{json.dumps({"model": "Bob", "message": {"role": "assistant", "content": ""}, "done": True})}\n'.encode('utf-8')
                        else:
                            yield b"data: [DONE]\n\n"
                        continue
                    try:
                        data = json.loads(line[6:])
                        
                        # VALIDATION: Discard chunks that don't have choices
                        if not is_native and "choices" not in data and not line.endswith("[DONE]"):
                            continue

                        data["model"] = "Bob"
                        if "id" in data:
                            data["id"] = "chatcmpl-Bob"

                        # Syntax Scrubber: Handle IQ4 'nested tag' hallucinations
                        choices = data.get("choices", [])
                        content = ""
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")

                            # Trace capture happens before the scrubber runs, so the
                            # transcript shows what the model actually emitted.
                            if content:
                                first_token_at = first_token_at or time.monotonic()
                                traced_text.append(content)
                            for _k in ("reasoning_content", "thinking", "thought"):
                                if delta.get(_k):
                                    traced_thinking.append(str(delta[_k]))

                            # Safety Monitor: 100k capacity for complex systems engineering.
                            # We track this REGARDLESS of scrubbing status to protect Distillation passes.
                            if content and not in_tool_tag:
                                turn_throughput += len(content)
                                if turn_throughput > 100000:
                                    logger.error(f"[Safety Monitor] Analytical capacity exceeded ({turn_throughput} chars). Triggering stability protocol.")
                                    # Inject closing tag if we are inside a tool call to prevent UI crash
                                    closure = ""
                                    if in_tool_tag and active_tag_name:
                                        logger.warning(f"[Safety Monitor] Force-closing tag </{active_tag_name}> due to capacity limit.")
                                        closure = f"</{active_tag_name}>\n\n[STABILITY MONITOR: Analytical capacity reached. Turn was terminated while '{active_tag_name}' was active. DO NOT re-read this file/data from the beginning. Use 'grep' or continue from line 1000+ if needed.]\n\n"
                                    
                                    delta["content"] = content + closure + "[STABILITY PROTOCOL: Analytical reasoning capacity exceeded (100k). Forcing turn completion.]"
                                    
                                    # Fragment Recovery: If server ends turn prematurely while tag is open
                                    finish_reason = choices[0].get("finish_reason")
                                    if (finish_reason == "length" or (is_native and data.get("done"))) and in_tool_tag and active_tag_name:
                                        logger.warning(f"[Safety Monitor] Server-side cutoff detected. Force-closing </{active_tag_name}>.")
                                        delta["content"] = (delta.get("content", "") or "") + f"</{active_tag_name}>\n\n[STABILITY PROTOCOL: Analytical capacity reached context limit. Session state preserved.]"
                                        # Ensure finish_reason is still set correctly for UI
                                        if not is_native:
                                            data["choices"][0]["finish_reason"] = "length"
                                        else:
                                            data["done"] = True

                                    if is_native:
                                        native_chunk = {"model": "Bob", "message": delta, "done": data.get("done", False)}
                                        yield f"{json.dumps(native_chunk)}\n".encode("utf-8")
                                    else:
                                        yield f"data: {json.dumps(data)}\n\n".encode("utf-8")
                                    return

                            if content and not scrub_disabled:
                                # Look-Ahead Reconstruction: Handle tags split across chunks
                                raw_content = lookahead_buffer + content
                                lookahead_buffer = ""
                                
                                # If chunk ends with a partial tag, hold it for the next packet
                                if "<" in raw_content and ">" not in raw_content[raw_content.rfind("<"):]:
                                    split_idx = raw_content.rfind("<")
                                    # Limit lookahead to avoid stalling on just a solitary '<'
                                    if len(raw_content) - split_idx < 100:
                                        lookahead_buffer = raw_content[split_idx:]
                                        content = raw_content[:split_idx]
                                        # IMPORTANT: Clear outgoing content so we don't send the partial tag yet
                                        delta["content"] = content
                                    else:
                                        content = raw_content
                                else:
                                    content = raw_content

                                # UNIVERSAL FIELD SCRUBBER: Sanitize all delta fields (content, reasoning_content, thought, etc.)
                                scrub_targets = ["thinking", "thought", "thought_process", "read_file", "write_to_file", "execute_command"]
                                for key, value in list(delta.items()):
                                    if isinstance(value, str) and value:
                                        # Track openers in this Turn/Request
                                        for opener in re.findall(r'<\s*([a-zA-Z0-9_]+)\s*>', value):
                                            seen_openers.add(opener.lower())
                                        
                                        # Identify and strip dangling closures
                                        closures = re.findall(r'</\s*([a-zA-Z0-9_]+)\s*>', value, re.IGNORECASE)
                                        for closure in closures:
                                            if closure.lower() not in seen_openers:
                                                if closure.lower() in scrub_targets:
                                                    logger.warning(f"[Scrubber] Stripped dangling tag from delta['{key}']: </{closure}>")
                                                    value = re.sub(f'</\\s*{re.escape(closure)}\\s*>', "", value, flags=re.IGNORECASE)
                                        
                                        delta[key] = value

                                # Standard content extraction for tool-state tracking
                                content = delta.get("content", "")

                                if in_tool_tag:
                                    if "<task_progress>" in content:
                                        in_progress_block = True
                                        content_buffer += content
                                        delta["content"] = " " 
                                    elif "</task_progress>" in content:
                                        in_progress_block = False
                                        content_buffer += content
                                        delta["content"] = " " 
                                    elif active_tag_name and f"</{active_tag_name}>" in content:
                                        if content_buffer:
                                            clean_progress = content_buffer.replace("<task_progress>", "### Progress:\n").replace("</task_progress>", "")
                                            delta["content"] = content + "\n\n" + clean_progress
                                            content_buffer = ""
                                        else:
                                            delta["content"] = content
                                        in_tool_tag = False
                                        active_tag_name = ""
                                    elif in_progress_block:
                                        content_buffer += content
                                        delta["content"] = " " 
                                    else:
                                        delta["content"] = content
                                else:
                                    tag_match = re.search(r'<([a-z0-9_]+)>', content)
                                    if tag_match:
                                        tag_name = tag_match.group(1)
                                        if tag_name in ["read_file", "write_to_file", "search_files", "execute_command", 
                                                      "list_files", "list_dir", "grep_search", "read_browser_page",
                                                      "replace_in_file", "insert_content", "ask_followup_question", "attempt_completion"]:
                                            in_tool_tag = True
                                            active_tag_name = tag_name
                                            logger.info(f"[Scrubber] Detected tool call across window: <{tag_name}>.")
                                    delta["content"] = content
                            elif content and scrub_disabled:
                                # Distillation path: Scrubber is off, but watchdog already tracked throughput above
                                delta["content"] = content

                        if is_native:
                            # Path 2: OpenAI backend -> Native client (translate)
                            token = delta.get("content", "")
                            done = choices[0].get("finish_reason") is not None
                            ollama_chunk = {
                                "model": "Bob", "message": {"role": "assistant", "content": token}, "done": done
                            }
                            yield f"{json.dumps(ollama_chunk)}\n".encode('utf-8')
                        else:
                            # Path 3: OpenAI backend -> OpenAI client (direct proxy)
                            yield f"data: {json.dumps(data)}\n\n".encode('utf-8')
                    except Exception:
                        rewritten = re.sub(r'("model"\s*:\s*")[^"]+(")', r'\1Bob\2', line)
                        yield f"{rewritten}\n\n".encode('utf-8')

            # FINAL FLUSH: Handle dangling tags AND held lookahead fragments
            final_fix = ""
            if lookahead_buffer:
                final_fix += lookahead_buffer
            
            if in_tool_tag and active_tag_name:
                if content_buffer:
                    final_fix += "\n\n" + content_buffer.replace("<task_progress>", "### Progress:\n").replace("</task_progress>", "")
                final_fix += f"</{active_tag_name}>"
                logger.info(f"[Scrubber] Performing final auto-close for <{active_tag_name}>.")

            if final_fix:
                if is_native:
                    yield f'{json.dumps({"model": "Bob", "message": {"role": "assistant", "content": final_fix}, "done": True})}\n'.encode('utf-8')
                else:
                    final_chunk = {"id": "chatcmpl-Bob", "object": "chat.completion.chunk", "model": "Bob",
                                  "choices": [{"index": 0, "delta": {"content": final_fix}, "finish_reason": "stop"}]}
                    yield f"data: {json.dumps(final_chunk)}\n\n".encode('utf-8')
                    yield b"data: [DONE]\n\n"

    except (GeneratorExit, asyncio.CancelledError):
        tracer.note("STREAM CANCELLED by client")
    except Exception as e:
        logger.error(f"Stream proxy error: {e}")
        tracer.error(f"stream proxy: {e}")
        if is_native:
            yield f'{json.dumps({"model": "Bob", "message": {"role": "assistant", "content": f"⚠️ Error: {str(e)}"}, "done": True})}\n'.encode('utf-8')
        else:
            err_chunk = {"id": "chatcmpl-Bob", "object": "chat.completion.chunk", "model": "Bob",
                          "choices": [{"index": 0, "delta": {"content": f"\n\n⚠️ **Error:** {str(e)}"}, "finish_reason": "error"}]}
            yield f"data: {json.dumps(err_chunk)}\n\n".encode('utf-8')
            yield b"data: [DONE]\n\n"
    finally:
        _release()
        tracer.stream_done(
            "".join(traced_text),
            "".join(traced_thinking),
            first_token=(first_token_at - stream_started) if first_token_at else None,
            total=time.monotonic() - stream_started,
        )

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/api/tags")
@app.get("/v1/models")
async def list_models(request: Request):
    """Returns a unified model list to satisfy both Ollama and OpenAI API clients."""
    is_tags = "tags" in str(request.url)
    bob_model = {
        "name": "Bob", "model": "Bob", "modified_at": "2026-03-16T00:00:00Z", "size": 0,
        "digest": "bob-identity",
        "details": {"family": "llama", "parameter_size": "Expert", "quantization_level": "Q8_0"}
    } if is_tags else {
        "id": "Bob", "object": "model", "created": int(time.time()), "owned_by": "System"
    }

    if is_tags:
        return JSONResponse(content={"models": [bob_model]})
    return JSONResponse(content={"object": "list", "data": [bob_model]})

@app.get("/health")
async def health_check():
    """Debug state."""
    loaded = await get_loaded_models()
    return JSONResponse(content={
        "loaded_models": loaded,
        "expert_warm": time.time() < expert_warm_until,
        "expert_mode": expert_mode,
        "vram_locked": vram_locked,
        "live_builds": sorted(_live_builds),
        "gpu_lock_held": gpu_lock.locked()
    })

@app.post("/v1/shutdown_expert")
async def shutdown_expert():
    """
    Explicitly shutdown any managed expert processes and release VRAM.

    Declines while another build is live. This endpoint is called from the
    builder's EXIT trap, which fires once per CONTAINER rather than once per
    build: with two builds overlapping, the first to finish would sleep the
    shared engine out from under the second AND clear vram_locked - which
    re-armed the idle janitor to sleep it again every five minutes for the rest
    of the surviving build, stalling it mid-turn each time.

    _docker_safety_monitor deregisters a container before calling this, so the
    last build out still releases the VRAM.
    """
    global expert_warm_until, vram_locked

    if _live_builds:
        logger.info(
            f"shutdown_expert: declining - {len(_live_builds)} build(s) still live "
            f"({', '.join(sorted(_live_builds))}). The expert is shared."
        )
        return JSONResponse(content={
            "status": "declined",
            "reason": "builds_live",
            "live_builds": sorted(_live_builds),
        })

    expert_warm_until = 0
    vram_locked = False
    
    killed_count = 0
    for model_name, proc in list(_managed_processes.items()):
        if proc.poll() is None:
            logger.info(f"Shutting down managed process for {model_name}...")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            killed_count += 1
        
        # Cleanup state
        if model_name in _managed_processes:
            del _managed_processes[model_name]
        if model_name in _llamacpp_ready_events:
            _llamacpp_ready_events[model_name].clear()
            
    # Sweep by actual process name. killall matches the exact command name, so a
    # hardcoded "llama-server" misses the unified `llama serve` binary entirely
    # (its process is named after LLAMACPP_BINARY) while still matching Ollama's
    # own internal runner at /usr/local/lib/ollama/llama-server. Derive the name
    # from the configured binary so the sweep tracks whatever is actually managed.
    sweep_names = []
    managed_name = os.path.basename(LLAMACPP_BINARY)
    if managed_name:
        sweep_names.append(managed_name)
    if "llama-server" not in sweep_names:
        sweep_names.append("llama-server")

    for name in sweep_names:
        try:
            subprocess.run(["killall", "-9", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            logger.info(f"VRAM Cleanup: Executed killall -9 {name} sweep.")
        except Exception:
            pass

    logger.info(f"VRAM Cleanup: Terminated {killed_count} tracked expert processes.")

    # The sweep above kills managed subprocesses. A vLLM expert is neither managed
    # nor a subprocess, so killing is not the lever - sleeping is. The container
    # keeps running (this process does not own it) but the weights leave the GPU,
    # which is what a caller asking to shut the expert down actually wants.
    expert_cfg = _resolve_config(EXPERT_MODEL)
    if _is_vllm_provider(expert_cfg):
        if await _vllm_sleep(expert_cfg):
            logger.info("VRAM Cleanup: vLLM expert is asleep; its VRAM is released.")
        else:
            logger.warning(
                "VRAM Cleanup: vLLM expert did NOT sleep - its VRAM is still held. "
                "To release it fully: cd ../HyperQwen/qwen4 && docker compose down"
            )
    return JSONResponse(content={"status": "ok", "processes_killed": killed_count})

async def _read_turn(request: Request) -> dict:
    """
    The request body, with the message the user typed back in last place.

    Every turn handler reads its body through here, never request.json()
    directly: Open WebUI 0.13 appends its own memory recall after the user's
    message, and every `messages[-1]` below - each `!` command, the ping
    detectors, the build offer - would read that instead (see owui.py).
    Idempotent, and Starlette caches the parsed body, so both readers of one
    request see the same list.
    """
    body = await request.json()
    body["messages"] = owui.put_typed_turn_last(body.get("messages", []))
    return body


@app.post("/api/chat")
@app.post("/v1/chat/completions")
async def proxy_ollama(request: Request):
    """
    Main entry point for AI chat requests.

    A thin wrapper around the orchestrator proper, so the build-finished offer
    can ride on whatever this turn was already going to say. The alternative -
    announcing the finished build on its own - would mean swallowing the user's
    message to say it.
    """
    await _remember_owui_chat(request)
    response = await _orchestrate(request)
    return await _attach_build_offer(request, response)


async def _remember_owui_chat(request: Request) -> None:
    """Note which Open WebUI chat the bound project is talked to from, so a
    build's question can be written straight into it (owui_push.py)."""
    try:
        if not request.headers.get(owui.CHAT_ID_HEADER):
            return
        body = await _read_turn(request)
        messages = body.get("messages", [])
        if not _is_plain_user_turn(messages):
            return
        project_dir = _get_bound_project_dir(messages)
        if project_dir:
            await asyncio.to_thread(owui_push.remember_chat, project_dir, request.headers)
    except Exception as e:  # noqa: BLE001 - a courtesy, never the user's reply
        logger.warning(f"Could not note the Open WebUI chat: {e}")


async def _attach_build_offer(request: Request, response):
    """
    Prepend the one-time "a build finished on this branch" offer, if one is due.

    Deliberately not a model instruction: a 3B router asked to mention a branch
    mentions it about as often as it invents one. The text is the orchestrator's
    and reaches the user verbatim, exactly like a command response.
    """
    try:
        if response.headers.get(SILENT_HEADER):
            return response

        body = await _read_turn(request)
        messages = body.get("messages", [])
        if not _is_plain_user_turn(messages):
            return response
        # `!ship` prints the branch itself; the offer above it is noise.
        if str(messages[-1].get("content", "")).strip().lower().startswith("!ship"):
            return response

        project_dir = _get_bound_project_dir(messages)
        if not project_dir:
            return response
        # What builds did since the last message, then any one-time offer.
        # Events already pushed into the chat (owui_push.py) are marked seen
        # and are not repeated here.
        parts = [p for p in (ship.unseen_events(project_dir), ship.pending_offer(project_dir)) if p]
        if not parts:
            return response

        is_native = "/api/chat" in str(request.url.path)
        return _prefix_response(response, "\n\n".join(parts) + "\n\n---\n\n", is_native)
    except Exception as e:
        # An offer is a courtesy. It never costs the user their reply.
        logger.warning(f"Could not attach the build offer: {e}")
        return response


def _is_plain_user_turn(messages: list) -> bool:
    """True for a person typing, false for Open WebUI's pings and agent traffic."""
    if not messages or messages[-1].get("role") != "user":
        return False
    content = str(messages[-1].get("content", "")).lower()
    if "### task:" in content:
        return False
    if any(kw in content for kw in ("generate a title", "generate a short title",
                                    "suggest 3-5", "short label", "tags")):
        return False
    for m in messages:
        if m.get("role") == "system":
            sys_content = str(m.get("content", "")).lower()
            if "you are cline" in sys_content or "distillation" in sys_content:
                return False
    return True


def _prefix_response(response, text: str, is_native: bool):
    """
    Put `text` in front of a reply that has already been built.

    Handles the three shapes this endpoint returns: an SSE stream, an Ollama
    line-JSON stream, and a one-shot JSON body in either dialect. Anything else
    (an error, an unrecognised body) passes through untouched - a failed prefix
    must never eat the reply.
    """
    if isinstance(response, StreamingResponse):
        original = response.body_iterator

        async def _generator():
            if is_native:
                yield f"{json.dumps({'model': 'Bob', 'message': {'role': 'assistant', 'content': text}, 'done': False})}\n".encode("utf-8")
            else:
                chunk = {
                    "id": "chatcmpl-Bob", "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": "Bob",
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
            async for chunk in original:
                yield chunk

        return StreamingResponse(_generator(), media_type=response.media_type,
                                 status_code=response.status_code)

    if isinstance(response, JSONResponse) and response.status_code == 200:
        try:
            data = json.loads(response.body)
        except Exception:
            return response
        if isinstance(data.get("message"), dict):
            target = data["message"]
        elif data.get("choices"):
            target = data["choices"][0].get("message")
        else:
            return response
        if not isinstance(target, dict):
            return response
        target["content"] = text + str(target.get("content", ""))
        return JSONResponse(content=data)

    return response


async def _orchestrate(request: Request):
    """
    Orchestration, triage, interception, and VRAM management for one chat turn.
    """
    global vram_locked, expert_warm_until, expert_last_used, expert_mode, last_comfy_history_count

    body = await _read_turn(request)
    is_streaming = body.get("stream", True)
    messages = body.get("messages", [])
    path = str(request.url.path)
    is_native = "/api/chat" in path

    is_background_task = False
    if messages:
        last_msg = messages[-1]
        last_content = str(last_msg.get("content", "")).lower()
        role = last_msg.get("role", "")

        # 1. Generation State Tracking
        is_busy = await is_comfy_active()
        current_history_count = await get_comfy_history_count()
        has_finished_gen = current_history_count > last_comfy_history_count
        has_gen_signal = is_busy or has_finished_gen

        # 2. Categorization
        # Detect UI-injected context tags
        system_content = "".join([m.get("content", "") for m in messages if m.get("role") == "system"]).lower()
        has_injected_context = "the requested image has been created" in system_content or "<context>" in system_content

        # Background tasks (Follow-ups, titles, etc.)
        is_suggestion_ping = any(kw in last_content for kw in ["suggest 3-5", "generate a title", "generate a short title", "summarize", "short label", "tags"])
        
        # Suppress suggestions immediately after a build launch to conserve VRAM for the 35B Expert
        if is_suggestion_ping and any("build pipeline" in str(m.get("content", "")).lower() for m in messages[-3:]):
            logger.info("Suppressing suggestion ping due to recent build pipeline trigger.")
            is_suggestion_ping = False

        # Prompt Expansion (Inhibited by policy)
        is_expansion_ping = "generate a detailed prompt" in last_content or "### task:\ngenerate a detailed prompt" in last_content

        # Image Descriptions
        description_keywords = ["describe", "analyze", "summarize", "tell me about", "what is in this", "what do you see", "explain the image"]
        is_description_ping = has_injected_context or (
            any(kw in last_content for kw in description_keywords) and ("### task:" in last_content or len(last_content) < 400)
        )

        # Tool results
        is_tool_result = (role == "tool")
        is_image_tool = is_tool_result and any(kw in last_content for kw in ["![", "comfy", "image_url", "image/"])
        is_search_tool = is_tool_result and not is_image_tool
        
        # Search Intent (In user prompt)
        search_triggers = [
            "google", "find on the web", "look up", "latest news", "recent news", "current weather", 
            "what is the price of", "what is the status of", "current events", "today",
            "recently", "latest version of"
        ]
        is_search_query = (role == "user") and any(kw in last_content for kw in search_triggers)
        
        # Image Intent (In user prompt). EMPTY, and deliberately so: this list
        # routed the turn to the Router model (see Rule B below), which was right
        # only while ComfyUI could actually serve the request. It cannot - the
        # resident vLLM Expert holds the card - so every trigger here is now a
        # pure downgrade, answering a real question with the 1.5B model. "draw a"
        # in particular fires on "draw a diagram", "draw a comparison", "draw a
        # distinction": ordinary chat, silently sent to the wrong model.
        #
        # Kept as an empty list rather than deleted so the routing rule and the
        # background-task exclusion that reference is_image_query stay intact.
        # Restore the values below alongside ComfyUI in start_standalone.sh:
        #   ["generate an image", "create an image", "create a picture",
        #    "draw a", "make an image", "flux", "comfyui"]
        image_triggers = []
        is_image_query = (role == "user") and any(kw in last_content for kw in image_triggers)

        # History-based Search Detection (Check only last 2 messages)
        has_search_history = any(
            (m.get("role") == "tool" or "retrieved" in str(m.get("content", "")).lower() or "sources" in str(m.get("content", "")).lower()) 
            and not any(kw in str(m.get("content", "")).lower() for kw in ["![", "comfy", "image_url", "image/"])
            for m in messages[-2:]
        )
        
        # A turn the user typed as a `!` command is never a background ping. The
        # ping detectors above are bare substring matches, so a command's own
        # argument can trip them: an `!architect` brief with a `| tags |` row in
        # a table was read as Open WebUI's tag-generation task, and Rule E then
        # silenced it as a follow-up to the previous `!architect` - an empty
        # reply and no pass. Open WebUI's own task prompts start with
        # "### Task:", never "!", so this cannot let a real ping through.
        is_user_command = role == "user" and last_content.lstrip().startswith("!")
        if is_user_command:
            is_suggestion_ping = is_description_ping = is_expansion_ping = False

        # 3. Interception Rules
        # Rule A: Silence image tool outputs
        if is_image_tool:
            last_comfy_history_count = current_history_count
            asyncio.create_task(free_comfyui())
            return _silent_response(is_native)

        # Rule B: Silence expansions and fresh-image descriptions
        should_kill_comment = (is_description_ping and has_gen_signal)
        if should_kill_comment or is_expansion_ping:
            last_comfy_history_count = current_history_count
            asyncio.create_task(free_comfyui())
            return _silent_response(is_native)

        # Rule C: Route background pings to small model
        is_background_task = (is_suggestion_ping or is_description_ping or is_expansion_ping) and not (is_search_tool or is_search_query or has_search_history or is_image_query)

        # Rule D: Signal Reset (Manual user turns clear the state)
        if role == "user" and not (is_suggestion_ping or is_description_ping or is_expansion_ping or "### task:" in last_content):
            if current_history_count != last_comfy_history_count:
                last_comfy_history_count = current_history_count
                asyncio.create_task(free_comfyui())

        # Rule E: Suppress background tasks following maintenance commands
        maintenance_commands = ["!status", "!stop", "!move", "!build", "!architect",
                                "!bugfix", "!approve", "!review", "!restore",
                                "!lock", "!unlock",
                                "!write", "!readonly", "!undo", "!diff", "!pr",
                                "!ship", "!jira", "!docs", "!answer"]
        is_maintenance_followup = False
        if is_background_task and len(messages) >= 3:
            prev_user_msg = messages[-3].get("content", "").lower() if messages[-3].get("role") == "user" else ""
            if any(cmd in prev_user_msg for cmd in maintenance_commands):
                is_maintenance_followup = True
        
        if is_maintenance_followup:
            logger.info("Maintenance follow-up detected: Silencing background task.")
            return _silent_response(is_native)

        # Rule F: Suppress background tasks during active build pipelines
        if is_background_task and await is_pipeline_active():
            logger.info("Pipeline active: Silencing background task to save VRAM.")
            return _silent_response(is_native)

    # =============================================================================

    # Open the trace transcript for this turn. Everything the orchestrator says
    # to a model from here on is recorded in trace.log (see tracer.py).
    _last = messages[-1] if messages else {}
    tracer.start_turn(
        prompt=str(_last.get("content", "")),
        conv_id=mover.get_conversation_id(messages),
        streaming=is_streaming,
        native=is_native,
        kind="background ping" if is_background_task else "chat",
        role=_last.get("role", "user"),
    )

    # 2. Fast Exit for Background Traffic
    if not is_streaming and (time.time() < expert_warm_until or vram_locked):
        tracer.note("SILENCED: expert warm / VRAM locked — returning 'Analyzing...'")
        return _silent_response(is_native, "Analyzing...")

    # 3. Early Command Handling (Before Lock)
    prompt_lower = (messages[-1].get("content", "") if messages else "").lower()
    if not is_background_task:
        if "!lock" in prompt_lower:
            vram_locked = True
            return _command_response("🔒 **VRAM Locked.** Expert model is persistent.", is_streaming, is_native)
        elif "!unlock" in prompt_lower:
            vram_locked = False
            expert_warm_until = 0
            await verified_unload(EXPERT_MODEL)
            await verified_unload(ROUTER_MODEL)
            await free_comfyui()
            return _command_response("🔓 **VRAM Unlocked.** Memory cleared (Expert, Router, & ComfyUI).", is_streaming, is_native)
        elif "!code" in prompt_lower:
            expert_mode = "coding"
            logger.info("Command: Switched to Coding Mode.")
        elif "!general" in prompt_lower:
            expert_mode = "general"
            logger.info("Command: Switched to General Mode.")
        elif prompt_lower.lstrip().startswith("!answer"):
            project_dir = _get_bound_project_dir(messages)
            if not project_dir:
                return _command_response("⚠️ **No project bound.**", is_streaming, is_native)
            rest = messages[-1].get("content", "").strip()[len("!answer"):].strip()
            logger.info("Command: Answer to a build question.")
            answer_msg = await asyncio.to_thread(_answer_build_question, project_dir, rest)
            return _command_response(answer_msg, is_streaming, is_native)
        elif prompt_lower.lstrip().startswith("!jira"):
            rest = messages[-1].get("content", "").strip()[len("!jira"):].strip()
            logger.info(f"Command: Jira ({rest or 'status'}).")
            jira_msg = await _handle_jira_command(messages, rest)
            return _command_response(jira_msg, is_streaming, is_native)
        elif prompt_lower.lstrip().startswith("!docs"):
            rest = messages[-1].get("content", "").strip()[len("!docs"):].strip()
            logger.info(f"Command: Docs ({rest or 'update'}).")
            docs_msg = await _handle_docs_command(_get_bound_project_dir(messages), rest)
            return _command_response(docs_msg, is_streaming, is_native)
        elif "!move" in prompt_lower:
            logger.info("Command: Move initiated.")
            # VS Code only opens when explicitly requested via `!move --open`.
            success = mover.handle_move(messages, open_editor="--open" in prompt_lower)
            msg = "Files moved!" if "Moved" in success else "Files failed to move!"
            return _command_response(msg, is_streaming, is_native)
        elif "!restore" in prompt_lower:
            # Checked before !architect and !bugfix: "!restore bugfix" contains
            # the substring "bugfix", and this dispatcher matches on `in`, so the
            # bugfix gate would otherwise swallow it and launch a 20-minute pass
            # in response to a request to undo one.
            requested = next((k for k in DESIGN_PASSES if k in prompt_lower), None)
            if not requested:
                return _command_response(
                    f"⚠️ **Which one?** `!restore " +
                    "` or `!restore ".join(DESIGN_PASSES) + "`.",
                    is_streaming, is_native)
            logger.info(f"Command: Restoring archived {requested} document.")
            return _command_response(
                _restore_design_document(messages, requested), is_streaming, is_native)
        elif "!architect" in prompt_lower:
            logger.info("Command: Architect review gate triggered.")
            return await _maybe_await(_progress_command_response(
                _run_design_review(messages, "architect", streaming=is_streaming),
                is_streaming, is_native))
        elif "!bugfix" in prompt_lower:
            logger.info("Command: Bugfix review gate triggered.")
            return await _maybe_await(_progress_command_response(
                _run_design_review(messages, "bugfix", streaming=is_streaming),
                is_streaming, is_native))
        elif "!approve" in prompt_lower and _ci_failure_waiting(messages):
            project_dir = _get_bound_project_dir(messages)
            # `!approve all` also takes on the failures that predate this change.
            widen = bool(re.search(r"!approve\s+all\b", prompt_lower))
            logger.info(f"Command: CI failure approved{' (all)' if widen else ''}; "
                        f"launching the fix build.")
            fix_msg = await _launch_ci_fix(project_dir, messages, widen)
            return _command_response(fix_msg, is_streaming, is_native)
        elif "!approve" in prompt_lower:
            design_pass = _read_design_pass(messages)
            ui = _DESIGN_PASS_UI[design_pass]
            logger.info(f"Command: {design_pass} approved; resuming full build.")
            path = _design_review_path(messages, design_pass)
            if not path or not os.path.exists(path):
                return _command_response(
                    "⚠️ **Nothing to approve.** Run `!architect` or `!bugfix` first to "
                    "generate a plan.",
                    is_streaming, is_native
                )
            # Refuse here rather than letting the container discover it: the
            # pipeline stops on the same condition, but only after a cold model
            # load and a full re-run of the design pass.
            try:
                with open(path, "r", encoding="utf-8") as f:
                    reviewed = f.read()
            except Exception:
                reviewed = ""
            if UNCITED_MARKER in reviewed:
                return _command_response(
                    f"🛑 **Not approving a design built on unchecked claims.**\n\n"
                    f"`{path}` relies on existing code that, checked against the "
                    f"workspace, does not say what the design quotes. Building it "
                    f"would ship a feature wired to behaviour that is not there.\n\n"
                    f"- **Re-run:** `!architect` — it is shown the real files this time.\n"
                    f"- **Override:** fix the RELIES bullets in section 0 and delete the "
                    f"UNVERIFIED banner, then `!approve` again.\n"
                    f"- **Read it first:** `!review`",
                    is_streaming, is_native
                )
            if _is_unverified(reviewed):
                return _command_response(
                    f"🛑 **Not approving an unverified diagnosis.**\n\n"
                    f"The reproduction in `{path}` never failed the way the diagnosis "
                    f"predicts, so nothing here has been confirmed against running code. "
                    f"Building it would be a fix for a bug nobody has seen happen.\n\n"
                    f"- **Re-run with a sharper symptom:** `!bugfix <what you observe>`\n"
                    f"- **Override:** fix section 2 in that file and delete the "
                    f"UNVERIFIED banner, then `!approve` again.\n"
                    f"- **Read it first:** `!review`",
                    is_streaming, is_native
                )
            approve_msg = await _trigger_build_pipeline_safe(
                messages,
                extra_env={"DISTILL_RESUME": "1", "DISTILL_DESIGN_PASS": design_pass},
                mode_label=f"Approved (resuming from reviewed {ui['noun']})",
                skip_cooldown=True,
            )
            return _command_response(approve_msg, is_streaming, is_native)
        elif "!review" in prompt_lower:
            design_pass = _read_design_pass(messages)
            logger.info(f"Command: {design_pass} review requested.")
            return _command_response(
                _read_design_review(messages, design_pass), is_streaming, is_native
            )
        elif "!build" in prompt_lower:
            logger.info("Command: Build pipeline triggered.")
            build_msg = await _trigger_build_pipeline_safe(messages)
            return _command_response(build_msg, is_streaming, is_native)
        elif prompt_lower.startswith("!clone"):
            logger.info("Command: Clone triggered.")
            clone_msg = await asyncio.to_thread(_handle_clone_command, messages)
            return _command_response(clone_msg, is_streaming, is_native)
        elif "!write" in prompt_lower or "!readonly" in prompt_lower:
            enable = "!write" in prompt_lower
            conv_id = mover.get_conversation_id(messages)
            if enable and not _get_bound_project_dir(messages):
                return _command_response(
                    "⚠️ **No project bound.** Run `!clone <repo-url>` first, or bind an existing "
                    "checkout by symlinking it into `conversations/` (then `./bind_worktree.sh "
                    "<name>` gives its builds a worktree of their own).",
                    is_streaming, is_native
                )
            logger.info(f"Command: Write mode {'enabled' if enable else 'disabled'}.")
            return _command_response(repo_tools.set_write_mode(conv_id, enable), is_streaming, is_native)
        elif "!undo" in prompt_lower:
            project_dir = _get_bound_project_dir(messages)
            if not project_dir:
                return _command_response("⚠️ **No project bound.**", is_streaming, is_native)
            logger.info("Command: Undo session changes.")
            undo_msg = await asyncio.to_thread(
                repo_tools.undo_changes, project_dir, mover.get_conversation_id(messages)
            )
            return _command_response(undo_msg, is_streaming, is_native)
        elif "!diff" in prompt_lower:
            project_dir = _get_bound_project_dir(messages)
            if not project_dir:
                return _command_response("⚠️ **No project bound.**", is_streaming, is_native)
            logger.info("Command: Diff session changes.")
            diff_msg = await asyncio.to_thread(
                repo_tools.diff_changes, project_dir, mover.get_conversation_id(messages)
            )
            return _command_response(diff_msg, is_streaming, is_native)
        elif prompt_lower.startswith("!pr"):
            project_dir = _get_bound_project_dir(messages)
            if not project_dir:
                return _command_response("⚠️ **No project bound.**", is_streaming, is_native)
            # Title is the remainder of the line, preserving the user's casing.
            title = messages[-1].get("content", "").strip()[len("!pr"):].strip()
            logger.info("Command: Pull request requested.")
            pr_msg = await asyncio.to_thread(
                repo_tools.create_pull_request, project_dir,
                mover.get_conversation_id(messages), title
            )
            return _command_response(pr_msg, is_streaming, is_native)
        elif prompt_lower.startswith("!ship"):
            project_dir = _get_bound_project_dir(messages)
            if not project_dir:
                return _command_response("⚠️ **No project bound.**", is_streaming, is_native)
            # Two steps on purpose. A squash-merge rewrites the default branch
            # and cannot be undone from chat, so the bare command only ever
            # describes what it would do.
            rest = messages[-1].get("content", "").strip()[len("!ship"):].strip()
            word = rest.lower().lstrip("-")
            if word in ("confirm", "yes", "y"):
                logger.info("Command: Ship confirmed; opening the PR for the CI gate.")
                ship_msg = await asyncio.to_thread(ship.confirm, project_dir)
                _start_ci_watch_if_due(project_dir)
            elif word == "status":
                logger.info("Command: Ship status requested.")
                ship_msg = await asyncio.to_thread(ship.status, project_dir)
                _start_ci_watch_if_due(project_dir)
            elif word == "recheck":
                logger.info("Command: Ship recheck requested.")
                ship_msg = await asyncio.to_thread(ship.recheck, project_dir)
                _start_ci_watch_if_due(project_dir)
            elif word == "watch":
                logger.info("Command: Ship watch requested.")
                ship_msg = await asyncio.to_thread(ship.resume_watch, project_dir)
                _start_ci_watch_if_due(project_dir)
            else:
                logger.info("Command: Ship proposal requested.")
                ship_msg = await asyncio.to_thread(ship.propose, project_dir, rest)
            return _command_response(ship_msg, is_streaming, is_native)
        elif "!stop" in prompt_lower:
            logger.info("Command: Stop pipeline triggered.")
            stop_msg = _stop_build_pipeline()
            return _command_response(stop_msg, is_streaming, is_native)
        elif "!status" in prompt_lower:
            logger.info("Command: Status check triggered.")
            status_msg = _check_build_status()
            return _command_response(status_msg, is_streaming, is_native)
        elif "!logs" in prompt_lower:
            logger.info("Command: Logs check triggered.")
            logs_msg = _check_build_logs()
            return _command_response(logs_msg, is_streaming, is_native)

    # 4. Request Orchestration
    try:
        # Increase timeout to 5 minutes to accommodate 35B model context processing
        await asyncio.wait_for(gpu_lock.acquire(), timeout=300.0)
    except asyncio.TimeoutError:
        return JSONResponse(status_code=503, content={"error": "The orchestrator is busy."})

    lock_held = True
    try:
        current_time = time.time()
        is_expert_warm = current_time < expert_warm_until

        # Determine target model and load strategy
        target_model = ROUTER_MODEL
        keep_alive = 0
        is_cold_expert = False

        # --- Router-Forwarded Request (from Raspberry Pi) ---
        # If the Pi router already triaged this request and decided it needs
        # the Expert, skip all local triage and go straight to the Expert model.
        is_router_forwarded = request.headers.get("X-Forwarded-By-Router", "").lower() == "true"

        if is_router_forwarded:
            target_model = EXPERT_MODEL
            keep_alive = "10m" if not vram_locked else "-1"
            # Only treat as cold if the expert isn't already warm and running
            is_cold_expert = not is_expert_warm
            if not vram_locked:
                expert_warm_until = current_time + 700
            logger.info(f"Router-forwarded request: Skipping triage, routing directly to Expert model (cold={is_cold_expert}).")
            tracer.route(target_model, "pre-triaged by Pi router", f"cold={is_cold_expert}")

        # --- Context-Aware Triage Override ---
        elif _get_bound_project_dir(messages) or "@" in prompt_lower:
            project_dir = _get_bound_project_dir(messages)
            target_model = EXPERT_MODEL
            keep_alive = "10m" if not vram_locked else "-1"
            is_cold_expert = not is_expert_warm
            if not vram_locked:
                expert_warm_until = current_time + 700
            expert_mode = "coding"
            logger.info(f"Project context detected ({'bound' if project_dir else '@mention'}): Routing to Expert model.")
            tracer.route(target_model, f"project context ({'bound' if project_dir else '@mention'})",
                         f"cold={is_cold_expert}, mode=coding")

            # Deciding this is project work outranks the keyword heuristics that
            # set is_background_task upstream, so the flag must not survive the
            # decision. Those heuristics match "describe"/"summarize"/"analyze"
            # as substrings in any message under 400 chars, which is an ordinary
            # question about the project as often as it is an Open WebUI title or
            # description ping. Left set, the flag reaches the payload block below
            # and clamps num_ctx to 2048 on a turn already routed to the Expert -
            # truncating the tool schemas and history out of a 128k prompt, so the
            # model answers with no context and invents unregistered tool names.
            if is_background_task:
                is_background_task = False
                logger.info("Reclassified background ping as project chat: keeping full Expert context.")
                tracer.note("RECLASSIFIED: background ping → project chat (full Expert context retained)")
        elif is_background_task or is_image_query or is_search_query or is_search_tool or has_search_history:
            target_model = ROUTER_MODEL
            if is_image_query:
                logger.info("Image generation intent detected: Routing to Router model.")
                tracer.route(target_model, "image generation intent")
            elif is_search_query or is_search_tool or has_search_history:
                source = "intent" if is_search_query else "result" if is_search_tool else "history"
                logger.info(f"Search {source} detected: Routing to Router model.")
                tracer.route(target_model, f"search {source}")
            else:
                logger.info("Routing background task to Router model.")
                tracer.route(target_model, "background task")
        elif any(kw in prompt_lower for kw in ["!dave", "hey dave"]):
            target_model = ROUTER_MODEL
            expert_warm_until = 0
            logger.info("Direct request for Router model.")
            tracer.route(target_model, "explicitly requested")
        elif any(kw in prompt_lower for kw in ["!expert", "hey expert", "!code", "!general"]):
            target_model = EXPERT_MODEL
            keep_alive = "10m"
            expert_warm_until = current_time + 700
            is_cold_expert = not is_expert_warm
            logger.info(f"Direct request for Expert model ({expert_mode}).")
            tracer.route(target_model, "explicitly requested", f"mode={expert_mode}")
        elif is_expert_warm or vram_locked:
            target_model = EXPERT_MODEL
            keep_alive = "10m" if not vram_locked else "-1"
            if not vram_locked:
                expert_warm_until = current_time + 700
            tracer.route(target_model, "already warm" if is_expert_warm else "VRAM locked")
        else:
            # Complexity Triage
            await sweep_vram_for_expert()
            analysis = await analyze_request(messages)
            await verified_unload(ROUTER_MODEL)

            if analysis.get("complexity", 1) > 6 or analysis.get("requires_tool", False):
                target_model = EXPERT_MODEL
                keep_alive = "3m" if analysis.get("followups") else 0
                if analysis.get("followups"):
                    expert_warm_until = current_time + 300
                is_cold_expert = True
                expert_mode = "coding" if analysis.get("is_coding") else "general"
                logger.info(f"Triage: Escalating to Expert model ({expert_mode}).")
                tracer.route(target_model, "triage escalated", f"mode={expert_mode}")
            else:
                logger.info("Triage: Router model sufficient.")
                tracer.route(target_model, "triage: router sufficient")

        # One place to stamp the last use, rather than at each of the five
        # branches above that extend the warm deadline. It also covers the two
        # that deliberately do NOT extend it (vram_locked holds the expert
        # resident, so the deadline is left alone) - those turns still used the
        # model, and the sleep timer must count from them.
        if target_model == EXPERT_MODEL:
            expert_last_used = current_time

        # --- Agent Detection ---
        # Detect if this is an automated agent (Cline or Distillation pass)
        is_agent_request = False
        for m in messages:
            if m.get("role") == "system":
                content = str(m.get("content", "")).lower()
                if "you are cline" in content or "distillation" in content or "architect" in content or "bugfix" in content or "engineer" in content:
                    is_agent_request = True
                    break

        # --- Context Binding & Tool Injection ---
        project_dir = _get_bound_project_dir(messages)
        # Resolved before pruning: _prune_messages can drop the first user
        # message, which is what the conversation id is derived from.
        conv_id = mover.get_conversation_id(messages)
        write_enabled = bool(project_dir) and repo_tools.is_write_enabled(conv_id)
        project_context = ""
        
        # Only inject if it's a bound project AND it's a direct user interaction (not an agent)
        if project_dir and target_model == EXPERT_MODEL and not is_agent_request:
            logger.info(f"Injecting project context from {project_dir}")
            tree = _get_project_tree(project_dir)
            skeleton = _get_symbol_skeleton(project_dir)
            mentions = _parse_file_mentions(messages[-1].get("content", ""), project_dir)
            
            project_context = (
                f"\n\n<PROJECT_CONTEXT>\n"
                f"You are working on a bound project: `{os.path.basename(project_dir)}`\n"
                f"File Tree:\n{tree}\n"
                f"Symbol Skeleton:\n{skeleton}\n"
            )
            if mentions:
                project_context += mentions
            project_context += "\n</PROJECT_CONTEXT>\n"
            if write_enabled:
                project_context += repo_tools.WRITE_MODE_GUIDANCE
            
            # Inject into the system message (or first available message)
            injected = False
            for m in messages:
                if m.get("role") == "system":
                    m["content"] = str(m.get("content", "")) + project_context
                    injected = True
                    break
            if not injected:
                messages.insert(0, {"role": "system", "content": f"Project Awareness Active.{project_context}"})

            tracer.system_prompt(project_context, source=project_dir)
            if write_enabled:
                tracer.note("WRITE MODE enabled for this conversation")

        # Define native tools
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "orchestrator_read_file",
                    "description": "Reads the entire content of a file from the project directory. Use this when the Symbol Skeleton is insufficient.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path to the file"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "orchestrator_expand_dir",
                    "description": "Lists all files and symbols in a specific directory. Use this for recursive exploration of large codebases.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path to the directory"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "orchestrator_build_logs",
                    "description": "Fetches the latest terminal logs from the active background build pipeline (cline-builder Docker container). Use this when the user asks for the build status, errors, or insights into the build process.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ] if project_dir and target_model == EXPERT_MODEL and not is_agent_request else None

        # Write tools are additionally gated on the user having run !write.
        if tools and write_enabled:
            tools.extend(repo_tools.write_tool_schemas())

        if target_model == EXPERT_MODEL and is_cold_expert:
            await sweep_vram_for_expert()

        # --- Context Pruning (Analytical Resilience) ---
        messages = _prune_messages(messages)
        body["messages"] = messages

        # --- Resolve Provider Config ---
        target_config = _resolve_config(target_model)
        target_is_ollama = _is_ollama_provider(target_config)

        # Pre-load non-Ollama providers (Ollama auto-loads on request)
        if not target_is_ollama and (is_cold_expert or target_model != EXPERT_MODEL):
            await _provider_load(target_config)

        # --- Payload Config ---
        options = body.get("options", {})
        if is_background_task:
            options.update({"temperature": 0.0, "num_ctx": 2048,
                            "num_predict": ROUTER_BACKGROUND_MAX_TOKENS})
            if ROUTER_ON_CPU and target_model == ROUTER_MODEL:
                options["num_gpu"] = 0
            # If the expert is warm or a build is active, force the Router to unload
            # immediately. Skipped for a CPU-pinned Router: it is not competing for
            # the VRAM this is trying to protect, and unloading it only guarantees a
            # cold load on the next background task.
            elif expert_warm_until > time.time() or vram_locked:
                keep_alive = 0
                logger.info("Background task detected in build context: Forcing immediate Router unload.")
        elif target_model == EXPERT_MODEL:
            # Apply Thinking Mode parameters for Expert only if using the default model
            if EXPERT_MODEL == DEFAULT_EXPERT_MODEL:
                params = PARAMS_CODING if expert_mode == "coding" else PARAMS_GENERAL
                options.update(params)
                logger.debug(f"Applied expert parameters for {EXPERT_MODEL}")
            else:
                logger.info(f"Non-default expert {EXPERT_MODEL} detected; using default model settings.")
            
            options["num_ctx"] = EXPERT_CTX
        elif target_model == ROUTER_MODEL:
            # EXPERT_CTX here was the fall-through, not a decision: it asked a 1.5B
            # model for a 64k window, which Ollama clamps to its trained 32k and
            # sizes at 1.56 GiB. ROUTER_CTX is the considered value, and num_gpu
            # keeps the whole thing out of VRAM.
            options.update(_router_options(temperature=options.get("temperature", 0.7)))
        else:
            options.update({"temperature": options.get("temperature", 0.7), "num_ctx": EXPERT_CTX})

        body.update({"model": target_model, "keep_alive": keep_alive, "options": options})
        if tools:
            body["tools"] = tools
        logger.info(f"Executing {target_model} (ctx: {options['num_ctx']}, warm: {not is_cold_expert}, tools: {bool(tools)}, provider: {target_config.get('provider', 'ollama')})")
        tracer.note(
            f"DISPATCH {target_model} · ctx {options['num_ctx']} · "
            f"{'warm' if not is_cold_expert else 'cold load'} · "
            f"{len(tools) if tools else 0} tools · {target_config.get('provider', 'ollama')}"
        )

        # --- Compute Target URL ---
        if target_is_ollama:
            target_url = f"{_get_base_url(target_config)}{'/api/chat' if is_native else '/v1/chat/completions'}"
        else:
            target_url = f"{_get_base_url(target_config)}/v1/chat/completions"

        # --- Adapt body for provider ---
        dispatch_body = _adapt_body(body, target_config)

        if tools:
            # Shift to the Agentic Loop handler
            # This will release the lock internally when finished
            try:
                return await _handle_agentic_request(
                    dispatch_body, project_dir, target_url, is_native, gpu_lock,
                    target_is_ollama, conv_id=conv_id,
                    max_hops=AGENT_MAX_HOPS_WRITE if write_enabled else AGENT_MAX_HOPS,
                )
            finally:
                if lock_held:
                    gpu_lock.release()
                    lock_held = False

        if not is_streaming:
            try:
                post = http_client.post(target_url, json=dispatch_body, timeout=700.0,
                                        headers=_auth_headers(target_url))
                try:
                    resp = await (asyncio.wait_for(post, timeout=ROUTER_BACKGROUND_TIMEOUT)
                                  if is_background_task else post)
                except asyncio.TimeoutError:
                    logger.error(f"Background call to {target_model} exceeded "
                                 f"{ROUTER_BACKGROUND_TIMEOUT:.0f}s; abandoning it.")
                    return JSONResponse(status_code=504, content={"error": "Background task timed out."})
                if resp.status_code != 200:
                    error_text = ""
                    try:
                        error_text = resp.text[:300]
                    except Exception:
                        pass
                    logger.error(f"Inference failed ({resp.status_code}): {error_text}")
                    return JSONResponse(status_code=resp.status_code, content={"error": f"Inference failed: {error_text or 'unknown error'}"})
                data = resp.json()

                # Translate response format if needed
                if not target_is_ollama and is_native:
                    # OpenAI response → Ollama native format
                    choice = data.get("choices", [{}])[0]
                    data = {
                        "model": "Bob",
                        "message": choice.get("message", {"role": "assistant", "content": ""}),
                        "done": True
                    }
                else:
                    data["model"] = "Bob"
                    if "id" in data:
                        data["id"] = "chatcmpl-Bob"

                _msg = (data.get("message", {}) if is_native
                        else data.get("choices", [{}])[0].get("message", {}))
                tracer.final(_msg.get("content", ""), label="REPLY (one-shot)")
                return JSONResponse(content=data)
            finally:
                if lock_held:
                    gpu_lock.release()
                    lock_held = False

        lock_held = False
        return StreamingResponse(
            stream_proxy(target_url, dispatch_body, gpu_lock,
                         is_native=is_native, backend_is_ollama=target_is_ollama,
                         request_headers=dict(request.headers),
                         turn_id=tracer.current_turn(),
                         max_seconds=ROUTER_BACKGROUND_TIMEOUT if is_background_task else 0.0),
            media_type="application/x-ndjson" if is_native else "text/event-stream"
        )
    except Exception as e:
        logger.error(f"Orchestration Error: {e}")
        return JSONResponse(status_code=500, content={"error": "Internal orchestration error."})
    finally:
        if lock_held:
            gpu_lock.release()


# Marks a reply that is not one: a silenced background ping, or the
# "Analyzing..." placeholder a blocking client gets while the Expert is warm.
# _attach_build_offer refuses to spend its one-time offer on either.
SILENT_HEADER = "X-Bob-Silent"


def _silent_response(is_native: bool, text: str = ""):
    """Returns an empty assistant response to silently terminate an interaction."""
    headers = {SILENT_HEADER: "1"}
    if is_native:
        return JSONResponse(
            content={"model": "Bob", "message": {"role": "assistant", "content": text}, "done": True},
            headers=headers)
    return JSONResponse(content={
        "id": "chatcmpl-Bob", "object": "chat.completion", "created": int(time.time()), "model": "Bob",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]
    }, headers=headers)


def _command_response(text: str, is_streaming: bool = False, is_native: bool = False):
    """Returns a JSON response (streaming or one-shot) for internal orchestrator commands."""
    tracer.final(text, label="COMMAND (handled by the orchestrator, no model call)")
    if not is_streaming:
        if is_native:
            return JSONResponse(content={"model": "Bob", "message": {"role": "assistant", "content": text}, "done": True})
        return JSONResponse(content={
            "id": "chatcmpl-Bob", "object": "chat.completion", "created": int(time.time()), "model": "Bob",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        })

    async def _generator():
        if is_native:
            yield f"{json.dumps({'model': 'Bob', 'message': {'role': 'assistant', 'content': text}, 'done': False})}\n".encode('utf-8')
            yield f"{json.dumps({'model': 'Bob', 'done': True})}\n".encode('utf-8')
        else:
            chunk = {
                "id": "chatcmpl-Bob", "object": "chat.completion.chunk", "created": int(time.time()), "model": "Bob",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode('utf-8')
            yield b"data: [DONE]\n\n"

    return StreamingResponse(_generator(), media_type="application/x-ndjson" if is_native else "text/event-stream")


async def _maybe_await(value):
    """
    Await a coroutine, pass a plain value through.

    _progress_command_response returns a StreamingResponse directly but a
    coroutine on the blocking path, because the blocking path has to drain the
    generator before it knows the body. One helper keeps both call sites a
    single expression.
    """
    if inspect.isawaitable(value):
        return await value
    return value


def _progress_command_response(agen, is_streaming: bool = False, is_native: bool = False):
    """
    Response for a command that reports progress while it works.

    Takes the (is_final, text) generator described on _run_design_review. A
    streaming client gets every item as it happens; a blocking one gets only the
    final text, exactly as before. The distinction matters because the router
    forwards with httpx.Timeout(700.0), which for a stream is the gap between
    chunks - so a stream that keeps talking survives a 45-minute pass, and a
    blocking call cannot and must not try.
    """
    if not is_streaming:
        async def _drain() -> str:
            final = ""
            async for is_final, text in agen:
                if is_final:
                    final = text
            return final

        async def _blocking():
            text = await _drain()
            tracer.final(text, label="COMMAND (handled by the orchestrator, no model call)")
            if is_native:
                return JSONResponse(content={"model": "Bob", "message": {"role": "assistant", "content": text}, "done": True})
            return JSONResponse(content={
                "id": "chatcmpl-Bob", "object": "chat.completion", "created": int(time.time()), "model": "Bob",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            })
        return _blocking()

    async def _generator():
        final = ""
        try:
            async for is_final, text in agen:
                if is_final:
                    final = text
                if is_native:
                    yield f"{json.dumps({'model': 'Bob', 'message': {'role': 'assistant', 'content': text}, 'done': False})}\n".encode("utf-8")
                else:
                    chunk = {
                        "id": "chatcmpl-Bob", "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": "Bob",
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
        finally:
            # In a finally so a disconnected client still closes the transcript
            # rather than leaving the turn open in the trace.
            tracer.final(final, label="COMMAND (handled by the orchestrator, no model call)")
        if is_native:
            yield f"{json.dumps({'model': 'Bob', 'done': True})}\n".encode("utf-8")
        else:
            yield b"data: [DONE]\n\n"

    return StreamingResponse(_generator(), media_type="application/x-ndjson" if is_native else "text/event-stream")


PATH_TOOLS = ("orchestrator_read_file", "orchestrator_expand_dir")


def _execute_tool(name: str, args: dict, project_dir: str, conv_id: str = "") -> str:
    """Executes a native orchestrator tool."""
    # Write tools live in repo_tools and are self-gating; execute() returns None
    # for anything it does not own, so the read-only handlers below still run.
    write_result = repo_tools.execute(name, args, project_dir, conv_id)
    if write_result is not None:
        return write_result

    # Only the path-based tools resolve a `path` argument. orchestrator_build_logs
    # is declared with no parameters, so gating every tool on `path` made it
    # permanently unreachable and burned hops on retries.
    safe_rel_path = ""
    abs_path = ""
    if name in PATH_TOOLS:
        path = args.get("path", "")
        if not path or not project_dir:
            return "Error: Missing path or project directory."
        safe_rel_path = mover.sanitize_path(path)
        abs_path = os.path.join(project_dir, safe_rel_path)

    if name == "orchestrator_read_file":
        try:
            if not os.path.exists(abs_path):
                return f"Error: File `{safe_rel_path}` not found."
            with open(abs_path, "r", encoding="utf-8") as f:
                content = f.read()
                # Satisfies the read-before-write rule enforced by repo_tools.
                repo_tools.mark_read(conv_id, abs_path)
                return content
        except Exception as e:
            return f"Error reading file: {e}"
            
    elif name == "orchestrator_build_logs":
        try:
            cmd = "docker ps -a --filter name=cline-builder --format '{{.Names}}' | head -n 1"
            container_name = subprocess.check_output(cmd, shell=True, text=True).strip()
            if not container_name:
                return "Error: No build pipelines found."
                
            logs_cmd = ["docker", "logs", "--tail", "200", container_name]
            result = subprocess.run(logs_cmd, capture_output=True, text=True)
            logs_output = (result.stdout + "\n" + result.stderr).strip()
            
            if not logs_output:
                return f"Logs for {container_name} are currently empty."
                
            if len(logs_output) > 5000:
                logs_output = "... [Logs Truncated]\n" + logs_output[-5000:]
            return f"Logs for {container_name}:\n{logs_output}"
        except Exception as e:
            return f"Error fetching logs: {e}"

    elif name == "orchestrator_expand_dir":
        try:
            if not os.path.exists(abs_path) or not os.path.isdir(abs_path):
                return f"Error: Directory `{safe_rel_path}` not found."
            
            # List files and symbols for this dir
            skeleton = [f"[EXPANDED DIR: {safe_rel_path}]"]
            signature_re = re.compile(r"^\s*(?:class|def|function|interface|type|async\s+function)\s+([a-zA-Z0-9_]+)", re.MULTILINE)
            
            for item in os.listdir(abs_path):
                item_path = os.path.join(abs_path, item)
                if os.path.isdir(item_path):
                    if item not in ["node_modules", ".git", "venv", ".venv", "__pycache__", "dist", "build"]:
                        skeleton.append(f"{item}/ (directory)")
                elif item.endswith((".py", ".ts", ".js", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp")):
                    try:
                        with open(item_path, "r", encoding="utf-8") as f:
                            content = f.read()
                            matches = signature_re.findall(content)
                            skeleton.append(f"{item}")
                            for m in matches:
                                skeleton.append(f"  - {m}")
                    except Exception:
                        skeleton.append(f"{item}")
            return "\n".join(skeleton)
        except Exception as e:
            return f"Error expanding directory: {e}"
            
    return f"Error: Unknown tool `{name}`"


def _finalize_agentic_response(data: dict, backend_is_ollama: bool, is_native: bool) -> dict:
    """Normalises a completed inference response into the shape the client expects."""
    if not backend_is_ollama and is_native:
        # Translate OpenAI response to Ollama native
        choice = data.get("choices", [{}])[0]
        return {
            "model": "Bob",
            "message": choice.get("message", {"role": "assistant", "content": ""}),
            "done": True
        }

    data["model"] = "Bob"
    if "id" in data:
        data["id"] = "chatcmpl-Bob"
    return data


async def _handle_agentic_request(body: dict, project_dir: str, target_url: str,
                                  is_native: bool, lock: asyncio.Lock, backend_is_ollama: bool = True,
                                  conv_id: str = "", max_hops: int = AGENT_MAX_HOPS):
    """
    Handles a tool-enabled request by recursively executing tools and re-running the LLM.
    Returns the final response (one-shot or stream).
    """
    MAX_HOPS = max_hops
    current_hops = 0

    # Tool results are the last unbounded input to the Expert. Each hop appends a
    # full result to the message list and re-sends the whole thing, and the list
    # never passes through _prune_messages again - so a 12-hop write turn that
    # reads a few large files grows the prompt without limit until the server
    # truncates it, silently, from the front.
    #
    # One budget for the whole turn rather than a per-call cap: hop 1 reading one
    # big file and hop 9 reading nine small ones cost the same and both have to
    # fit. Per call, half the turn's budget, so no single result can starve the
    # rest of the loop.
    tool_budget = int(EXPERT_CTX * CHARS_PER_TOKEN_DENSE * TOOL_RESULT_BUDGET_FRACTION)
    tool_result_chars = 0

    original_messages = body.get("messages", [])
    # For response parsing: native Ollama format only when backend is Ollama AND client is native
    response_is_native = backend_is_ollama and is_native
    
    while current_hops < MAX_HOPS:
        current_hops += 1
        logger.info(f"Agentic Loop: Hop {current_hops}/{MAX_HOPS}")
        tracer.hop_start(current_hops, MAX_HOPS, body.get("messages", []),
                         body.get("tools"), body.get("model", ""))

        # We always do a NON-STREAMING call for tools
        temp_body = body.copy()
        temp_body["stream"] = False

        hop_started = time.monotonic()
        try:
            resp = await http_client.post(target_url, json=temp_body, timeout=700.0,
                                          headers=_auth_headers(target_url))
            if resp.status_code != 200:
                tracer.error(f"hop {current_hops} returned HTTP {resp.status_code}")
                return JSONResponse(status_code=resp.status_code, content={"error": "Agentic inference failed."})

            data = resp.json()
            message = data.get("message", {}) if response_is_native else data.get("choices", [{}])[0].get("message", {})

            tool_calls = message.get("tool_calls", [])
            if not tool_calls:
                # No more tools, this is the final answer
                tracer.final(message.get("content", ""),
                             thinking=message.get("thinking"),
                             elapsed=time.monotonic() - hop_started,
                             label=f"FINAL (answered on hop {current_hops})")
                return JSONResponse(content=_finalize_agentic_response(data, backend_is_ollama, is_native))

            tracer.model_reply(
                content=message.get("content", ""),
                thinking=message.get("thinking"),
                tool_calls=tool_calls,
                elapsed=time.monotonic() - hop_started,
            )

            # Execute tools and append results
            original_messages.append(message)

            for tc in tool_calls:
                func = tc.get("function", {})
                name = func.get("name")
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}

                logger.info(f"Executing Tool: {name}({args})")
                tracer.tool_call(name, args)
                tool_started = time.monotonic()
                result = await asyncio.to_thread(_execute_tool, name, args, project_dir, conv_id)
                tracer.tool_result(name, result, time.monotonic() - tool_started)

                raw_len = len(result)
                per_call_cap = min(tool_budget // 2, max(0, tool_budget - tool_result_chars))
                # Below the floor a clip returns a stub with two elision markers
                # and almost no content, which reads as a broken tool rather than
                # an exhausted budget. Say what actually happened instead.
                if per_call_cap < TOOL_RESULT_MIN_CHARS:
                    result = (f"[Tool result suppressed: this turn's tool-output budget "
                              f"({tool_budget} characters) is spent. Summarise what you "
                              f"have and answer, or narrow the request.]")
                else:
                    result = _clip_text(result, per_call_cap, f"{name} output")
                tool_result_chars += min(raw_len, per_call_cap)
                if len(result) < raw_len:
                    logger.info(f"[Context Budget] Clipped {name} result "
                                f"{raw_len} -> {len(result)} chars "
                                f"({tool_result_chars}/{tool_budget} spent this turn).")
                    tracer.note(f"tool result clipped: {name} {raw_len} → {len(result)} chars")

                tool_msg = {
                    "role": "tool",
                    "name": name,
                    "content": result,
                    "tool_call_id": tc.get("id", f"call_{int(time.time())}")
                } if response_is_native else {
                    "role": "tool",
                    "content": result
                }
                original_messages.append(tool_msg)
                
            body["messages"] = original_messages
            
        except Exception as e:
            logger.error(f"Agentic Loop Error: {e}")
            tracer.error(f"agentic loop broke on hop {current_hops}: {e}")
            break

    # The hop budget is spent (or an error broke the loop). Previously this fell
    # straight through to a 500, discarding the last hop's tool results and
    # failing the turn even though nothing had gone wrong. Instead, make one
    # final tool-free call so the model answers with what it already gathered.
    logger.info("Agentic Loop: Budget spent — requesting final answer without tools.")
    tracer.note("HOP BUDGET SPENT — asking for a final answer with tools removed")

    final_body = body.copy()
    final_body["stream"] = False
    final_body.pop("tools", None)
    final_body.pop("tool_choice", None)
    # Sent as `user` rather than `system`: it lands immediately before generation
    # and every chat template renders it, whereas a trailing system message is
    # dropped by some. It is never persisted to the conversation.
    final_body["messages"] = list(body.get("messages", [])) + [{
        "role": "user",
        "content": (
            "You have reached the tool-call limit for this turn. Answer now using "
            "the information already gathered, and do not request more tools. If "
            "something remains unknown, say so briefly and answer with what you have."
        )
    }]

    final_started = time.monotonic()
    try:
        resp = await http_client.post(target_url, json=final_body, timeout=700.0,
                                      headers=_auth_headers(target_url))
        if resp.status_code == 200:
            payload = resp.json()
            msg = (payload.get("message", {}) if response_is_native
                   else payload.get("choices", [{}])[0].get("message", {}))
            tracer.final(msg.get("content", ""), elapsed=time.monotonic() - final_started,
                         label="FINAL (forced, budget spent)")
            return JSONResponse(content=_finalize_agentic_response(payload, backend_is_ollama, is_native))
        logger.error(f"Agentic Loop: Final answer call returned {resp.status_code}.")
        tracer.error(f"forced final answer returned HTTP {resp.status_code}")
    except Exception as e:
        logger.error(f"Agentic Loop: Final answer call failed: {e}")
        tracer.error(f"forced final answer failed: {e}")

    return JSONResponse(status_code=500, content={"error": "Agentic loop exceeded max hops or failed."})


# =============================================================================
# INTERNAL MANAGEMENT API (used by distill.py inside Docker containers)
# =============================================================================

@app.post("/internal/model/load")
async def internal_model_load(request: Request):
    """Load a model for a given provider config. Called by distill.py from inside Docker."""
    try:
        config = await request.json()
        # Translate Docker URLs to host URLs
        if "base_url" in config:
            config["base_url"] = _docker_to_host_url(config["base_url"])
        async with gpu_lock:
            await _provider_load(config)
        return JSONResponse(content={"status": "ok"})
    except Exception as e:
        logger.error(f"Internal model load failed: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/internal/build/event")
async def internal_build_event(request: Request):
    """
    A progress line from inside a build container (entrypoint.sh's report_event).

    Recorded in the build's workspace and shown above the next reply in that
    conversation. An unknown container is ignored: the event is a courtesy.
    """
    try:
        body = await request.json()
        container = str(body.get("container", ""))
        text = str(body.get("text", "")).strip()
        workspace = _build_workspaces.get(container)
        if not workspace or not text:
            return JSONResponse(status_code=404, content={"error": "unknown container"})
        await asyncio.to_thread(ship.record_event, workspace, text)
        return JSONResponse(content={"status": "ok"})
    except Exception as e:
        logger.warning(f"Could not record a build event: {e}")
        return JSONResponse(status_code=400, content={"error": str(e)})


# The files a build's question and its answer travel through. They live in the
# workspace, which the build sees as /workspace (entrypoint.sh's QUESTION_FILE
# and ANSWER_FILE): the question file means a build is listening right now.
BUILD_QUESTION_FILE = os.path.join(".cline_context", ".build_question")
BUILD_ANSWER_FILE = os.path.join(".cline_context", ".build_answer")
BUILD_QUESTION_MAX_CHARS = 3000


def _question_event(question: str, wait_secs: int) -> str:
    quoted = "\n".join(f"  > {line}" if line.strip() else "  >" for line in question.splitlines())
    return (f"❓ **The build is asking a question.** Reply `!answer <option number or your words>` "
            f"within {max(1, wait_secs // 60)} min, or it ends that phase and carries on:\n{quoted}")


@app.post("/internal/build/question")
async def internal_build_question(request: Request):
    """
    Cline, inside a build, stopped at an interactive question (entrypoint.sh's
    watchdog). There is no one at the container's terminal, so the question is
    put where someone is: the build's conversation, and - in a `!jira` run - a
    comment on the subtask being built. `!answer` sends the reply back.

    404 for an unknown container: the build then ends the phase at once instead
    of waiting for an answer that has nowhere to come from.
    """
    try:
        body = await request.json()
        container = str(body.get("container", ""))
        question = str(body.get("question", "")).strip()[:BUILD_QUESTION_MAX_CHARS]
        wait_secs = int(body.get("wait_secs") or 900)
        workspace = _build_workspaces.get(container)
        if not workspace or not question:
            return JSONResponse(status_code=404, content={"error": "unknown container"})
        text = _question_event(question, wait_secs)
        await asyncio.to_thread(ship.record_event, workspace, text, BUILD_QUESTION_MAX_CHARS + 400)
        await _comment_question_on_jira(workspace, question, wait_secs)
        # Into the chat now, not above the next reply: the answer window is short.
        # In the background, so a slow Open WebUI cannot time out the builder's post.
        _push_tasks.add(task := asyncio.create_task(_push_question(workspace)))
        task.add_done_callback(_push_tasks.discard)
        return JSONResponse(content={"status": "ok"})
    except Exception as e:
        logger.warning(f"Could not post a build question: {e}")
        return JSONResponse(status_code=400, content={"error": str(e)})


_push_tasks: set = set()


async def _push_question(workspace: str) -> None:
    try:
        if await owui_push.push_unseen_events(http_client, workspace):
            logger.info("Pushed the build's question into its Open WebUI chat.")
    except Exception as e:  # noqa: BLE001 - it still shows above the next reply
        logger.warning(f"Could not push the build question: {e}")


async def _comment_question_on_jira(workspace: str, question: str, wait_secs: int) -> None:
    """In a `!jira` run on this workspace, the question also goes on the subtask."""
    if not (_jira_running() and _jira_run is not None):
        return
    run_workspace = getattr(_jira_run.engine, "workspace", "") or ""
    if not run_workspace or os.path.realpath(run_workspace) != os.path.realpath(workspace):
        return
    key = (_jira_run.state or {}).get("current")
    if not key:
        return
    try:
        await asyncio.to_thread(
            _jira_run.jira.comment, key,
            f"❓ Agent DAVE's build is asking a question. Answer in the DAVE conversation with "
            f"!answer <option number or your words> within {max(1, wait_secs // 60)} min, "
            f"or the build ends that phase and carries on.\n\n{question}")
    except Exception as e:  # noqa: BLE001 - the conversation already has it
        logger.warning(f"Could not comment the build question on {key}: {e}")


def _answer_build_question(project_dir: str, answer: str) -> str:
    """`!answer <text>`: hand the reply to the build that is waiting for it."""
    answer = " ".join(answer.split())
    if not answer:
        return "⚠️ **Nothing to send.** Use `!answer <option number or your words>`."
    question_path = os.path.join(project_dir, BUILD_QUESTION_FILE)
    if not os.path.exists(question_path):
        return ("ℹ️ **No build is waiting for an answer.** Either nothing asked, or the "
                "wait ran out and the build carried on without one.")
    answer_path = os.path.join(project_dir, BUILD_ANSWER_FILE)
    tmp = answer_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(answer)
    os.replace(tmp, answer_path)
    ship.record_event(project_dir, f"📨 You answered: {answer}")
    return f"📨 **Sent to the build:** {answer}\n\nIt types it into Cline's prompt within a few seconds."


@app.post("/internal/model/unload")
async def internal_model_unload(request: Request):
    """Unload a model for a given provider config. Called by distill.py from inside Docker."""
    try:
        config = await request.json()
        if "base_url" in config:
            config["base_url"] = _docker_to_host_url(config["base_url"])
        model_name = config.get("model", "")
        provider = config.get("provider", "ollama")

        if provider == "ollama":
            base_url = config.get("base_url", "http://localhost:11434")
            try:
                await http_client.post(
                    f"{base_url}/api/generate",
                    json={"model": model_name, "keep_alive": 0},
                    timeout=5.0
                )
            except Exception as e:
                logger.warning(f"Internal Ollama unload failed: {e}")
        elif provider == "lmstudio":
            proc = await asyncio.create_subprocess_exec(
                "lms", "unload", model_name,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            await proc.communicate()
        elif provider == "llamacpp":
            await _stop_llamacpp_server(config)
        elif provider == "vllm":
            # distill.py calls this to free VRAM before a pass that needs a
            # different model - Pass 3 (test_engineer) runs an 18.2 GB Ollama
            # model that cannot fit beside a loaded expert. It reads "ok" as
            # "the VRAM is free", so only say that when the engine really slept.
            slept = await _vllm_sleep(config)
            if not slept:
                logger.warning(f"Internal unload: {model_name} did not sleep; "
                               f"VRAM is still held.")
                return JSONResponse(status_code=503,
                                    content={"status": "error", "unloaded": False,
                                             "detail": "vLLM did not enter sleep; "
                                                       "VRAM not released"})
            return JSONResponse(content={"status": "ok", "unloaded": True})

        return JSONResponse(content={"status": "ok"})
    except Exception as e:
        logger.error(f"Internal model unload failed: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


def _get_bound_project_dir(messages: list) -> Optional[str]:
    """Finds the project directory bound to the current conversation ID."""
    conv_id = mover.get_conversation_id(messages)
    conv_dir = "conversations"
    if not os.path.exists(conv_dir):
        return None
        
    for item in os.listdir(conv_dir):
        if item.endswith(f"_{conv_id}"):
            return os.path.join(conv_dir, item)
    return None


def _get_project_tree(project_dir: str) -> str:
    """Generates a pruned directory tree for the project."""
    try:
        # Full tree but pruned of noise
        cmd = ["tree", project_dir, "-I", "node_modules|.git|venv|.venv|__pycache__|dist|build|public|.knowledge_base|.cline_context|.cline_logs"]
        output = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        
        # Scale guard: truncate if too large
        if len(output) > 5000:
            # Fallback to depth 1 if still too large? Or just truncate.
            return output[:5000] + "\n... [Tree truncated for context safety]"
        return output
    except Exception:
        return ""


def _get_symbol_skeleton(project_dir: str) -> str:
    """Matches class and function signatures to create a project skeleton."""
    skeleton = ["[PROJECT SYMBOL SKELETON]"]
    
    # Simple regex-based extraction for Python, JS/TS, etc.
    # class\s+(\w+)|function\s+(\w+)|(\w+)\s*=\s*(async\s*)?\([^)]*\)\s*=>|def\s+(\w+)
    signature_re = re.compile(r"^\s*(?:class|def|function|interface|type|async\s+function)\s+([a-zA-Z0-9_]+)", re.MULTILINE)
    
    total_chars = 0
    MAX_SKELETON_CHARS = 10000
    
    for root, dirs, files in os.walk(project_dir):
        # Prune dirs
        dirs[:] = [d for d in dirs if d not in ["node_modules", ".git", "venv", ".venv", "__pycache__", "dist", "build", "public", ".knowledge_base", ".cline_context", ".cline_logs"]]
        
        for file in files:
            if file.endswith((".py", ".ts", ".js", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp")):
                rel_path = os.path.relpath(os.path.join(root, file), project_dir)
                try:
                    with open(os.path.join(root, file), "r", encoding="utf-8") as f:
                        content = f.read()
                        matches = signature_re.findall(content)
                        if matches:
                            file_block = [f"\n{rel_path}"]
                            for m in matches:
                                file_block.append(f"  - {m}")
                            
                            block_str = "\n".join(file_block)
                            if total_chars + len(block_str) > MAX_SKELETON_CHARS:
                                skeleton.append("\n... [Skeleton truncated: Use <expand_dir> or @filename for more detail]")
                                return "\n".join(skeleton)
                                
                            skeleton.append(block_str)
                            total_chars += len(block_str)
                except Exception:
                    continue
                    
    return "\n".join(skeleton)


def _parse_file_mentions(text: str, project_dir: str) -> str:
    """
    Detects @filename mentions and reads their content.

    Bounded as a group, not per file. The mentions are concatenated into the
    system message after _prune_messages has already run, so a turn mentioning
    four large files used to add unbounded content to a prompt nothing further
    downstream measures. Each file is clipped to what is left of the budget, and
    once it is spent the remaining mentions are named rather than read - the
    model can still see they exist and ask for one with a tool call.
    """
    mentions = re.findall(r"@([a-zA-Z0-9_\-\./\\]+\.[a-zA-Z0-9]+)", text)
    if not mentions:
        return ""

    remaining = int(EXPERT_CTX * CHARS_PER_TOKEN_DENSE * MENTION_BUDGET_FRACTION)
    deferred = []
    context_blocks = ["\n[REQUESTED FILE CONTENT]"]
    for filename in mentions:
        # Search for file in project_dir
        found_path = None
        for root, _, files in os.walk(project_dir):
            if filename in files:
                found_path = os.path.join(root, filename)
                break
            # Check for partial path matches (e.g. @src/main.py)
            normalized_target = filename.replace('\\', '/')
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), project_dir).replace('\\', '/')
                if rel == normalized_target or rel.endswith("/" + normalized_target):
                    found_path = os.path.join(root, f)
                    break
            if found_path:
                break
            
        if found_path:
            rel = os.path.relpath(found_path, project_dir)
            if remaining <= 0:
                deferred.append(rel)
                continue
            try:
                with open(found_path, "r", encoding="utf-8") as f:
                    content = f.read()
                clipped = _clip_text(content, remaining, f"{rel}")
                remaining -= min(len(content), remaining)
                context_blocks.append(f'\n<file name="{rel}">\n{clipped}\n</file>')
            except Exception as e:
                context_blocks.append(f"\n[Error reading {filename}: {e}]")

    if deferred:
        context_blocks.append(
            f"\n[Also mentioned, not read - the @mention budget was spent: "
            f"{', '.join(deferred)}. Use orchestrator_read_file for any of these.]"
        )

    return "\n".join(context_blocks) if len(context_blocks) > 1 else ""


def _handle_clone_command(messages: list) -> str:
    """Handles !clone command by cloning the repo into the conversation project directory."""
    try:
        last_msg = messages[-1].get("content", "").strip()
        parts = last_msg.split()
        repo_url = None
        kb_url = None
        
        for i, part in enumerate(parts):
            if part.startswith("http") or part.startswith("git@"):
                if i > 0 and parts[i-1] == "--kb":
                    kb_url = part
                elif repo_url is None:
                    repo_url = part
            elif part == "--repo" and i + 1 < len(parts):
                repo_url = parts[i+1]
                
        # Resolve target_dir
        repo_url_provided = repo_url is not None
        bound_dir = _get_bound_project_dir(messages)
        
        target_dir = None
        repo_name = "project"
        
        if repo_url_provided:
            repo_name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
            prefix = repo_name[:60]
            conv_id = mover.get_conversation_id(messages)
            target_dir = os.path.join("conversations", f"{prefix}_{conv_id}")
        elif bound_dir:
            target_dir = bound_dir
            repo_name = os.path.basename(bound_dir).split('_')[0]
        else:
            return "❌ **Clone Failed:** No repository URL provided and no existing project is bound."

        if os.path.exists(target_dir):
            if not kb_url:
                return f"✅ **Project Bound:** `{repo_name}` is already linked to this conversation."
            
            # If KB is provided, check if we need to clone it
            kb_dir = os.path.join(target_dir, ".knowledge_base")
            if os.path.exists(kb_dir):
                return f"✅ **Project & KB Bound:** `{repo_name}` is already linked with its knowledge base."
            
            logger.info(f"Existing project found, but KB is missing. Cloning KB from {kb_url}...")
            subprocess.run(["git", "clone", kb_url, kb_dir], check=True, capture_output=True)
            return f"✅ **Linked Knowledge Base:** Added `.knowledge_base/` to existing project `{repo_name}`."
            
        subprocess.run(["git", "clone", repo_url, target_dir], check=True, capture_output=True)
        
        msg = f"✅ **Cloned Repository:** `{repo_name}` into bound conversation folder.\n"
        
        if kb_url:
            kb_dir = os.path.join(target_dir, ".knowledge_base")
            subprocess.run(["git", "clone", kb_url, kb_dir], check=True, capture_output=True)
            msg += "✅ **Linked Knowledge Base:** Cloned into `.knowledge_base/`.\n"
            
        # Get pruned directory tree
        tree_cmd = ["tree", target_dir, "-L", "3", "-I", "node_modules|.git|venv|.venv|__pycache__|dist|build|public|.knowledge_base"]
        try:
            tree_output = subprocess.check_output(tree_cmd, text=True, stderr=subprocess.DEVNULL)
            msg += f"\n**Directory Structure:**\n```\n{tree_output}\n```"
        except Exception:
            pass
            
        return msg
        
    except subprocess.CalledProcessError as e:
        # Surface git's own stderr rather than "Process error occurred". That
        # string sent the reader to the logs to learn anything at all, and it is
        # the only thing the chat client shows - so a failure that names its own
        # cause ("Could not resolve host: host.docker.internal") arrived as a
        # generic error with no indication of WHICH url had been cloned, or that
        # a url had been extracted from the prompt at all.
        detail = (e.stderr.decode("utf-8", errors="ignore").strip()
                  if e.stderr else str(e))
        logger.error(f"Failed to clone: {detail}")
        # Last line first: git puts the fatal: on the end, after the progress.
        headline = detail.splitlines()[-1] if detail else "no output from git"
        return (f"❌ **Clone Failed:** {headline}\n\n"
                f"If you did not mean to clone anything, remove the `--repo`/`--kb` "
                f"flag from the command.")
    except Exception as e:
        return f"❌ **Error during clone:** {e}"


def _ephemeral_override(workspace: str) -> str:
    """The ephemeral-services override for this workspace's project, or ""."""
    name = os.path.basename(os.path.abspath(workspace or ""))
    project = name.rsplit("_", 1)[0] if "_" in name else name
    override = EPHEMERAL_SERVICES.get(project, "")
    return override if override and os.path.exists(override) else ""


def _reset_ephemeral_services(files: list[str]) -> None:
    """
    Remove a build's ephemeral services, data and all. Safe when there are none.

    Run before a build, so it never inherits a database a previous build (or a
    crashed one) left behind, and after it, so a finished build holds nothing.
    """
    if not any(f in EPHEMERAL_SERVICES.values() for f in files):
        return
    try:
        subprocess.run(
            ["docker", "compose", *files, "--profile", "build",
             "rm", "--stop", "--force", "--volumes", *EPHEMERAL_SERVICE_NAMES],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120, check=True,
        )
    except (subprocess.SubprocessError, OSError) as e:
        logger.warning(f"Pipeline: could not remove the ephemeral build services: {e}")


async def _release_ephemeral_services(container_name: str, files: list[str]) -> None:
    """
    Remove a finished build's ephemeral services, unless another build is live.

    There is one `build-postgres` for every build, and a build joins its network
    namespace. When a build starts while the previous container is still
    exiting (a design pass hands straight over to its build, as `!jira` does),
    the finished build's cleanup would remove the Postgres the new build has
    just joined, taking its network with it: every model call then fails with
    "Network is unreachable" and the build dies within a minute. The next build
    resets the services before it starts anyway, and the live build's own
    monitor removes them when it ends.
    """
    if _live_builds:
        logger.info(f"Pipeline: leaving the ephemeral build services up after {container_name}: "
                    f"{', '.join(sorted(_live_builds))} is using them.")
        return
    await asyncio.to_thread(_reset_ephemeral_services, files)


def _compose_files(workspace: str = "") -> list[str]:
    """
    The -f flags for the build container launch.

    A project listed in EPHEMERAL_SERVICES gets its own services and nothing
    else; every other build falls through to the developer-stack override below.

    Adds PIPELINE_COMPOSE_OVERRIDE only when its external network is actually
    present, so a box with veriform's stack down still builds normally instead of
    failing on a network compose cannot resolve.

    Network presence is not the same as the database being up, and this does not
    pretend otherwise: if the network exists but Postgres is stopped, the gate
    fails honestly on a refused connection rather than being skipped. That is the
    outcome we want - the pathology being fixed here is a gate that never got the
    chance to fail.
    """
    files = ["-f", PIPELINE_COMPOSE_FILE]

    ephemeral = _ephemeral_override(workspace)
    if ephemeral:
        logger.info(f"Pipeline: {ephemeral} applies; the build gets a fresh Postgres and Redis.")
        return files + ["-f", ephemeral]

    if not os.path.exists(PIPELINE_COMPOSE_OVERRIDE):
        return files

    try:
        present = subprocess.run(
            ["docker", "network", "inspect", PIPELINE_COMPOSE_OVERRIDE_NET],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        ).returncode == 0
    except (subprocess.TimeoutExpired, OSError) as e:
        # Not fatal. Falling back to the base file only costs DB-backed gates,
        # which is strictly better than refusing to build at all because the
        # docker CLI was slow to answer.
        logger.warning(f"Pipeline: could not check for {PIPELINE_COMPOSE_OVERRIDE_NET} ({e}). "
                       f"Building without {PIPELINE_COMPOSE_OVERRIDE}.")
        return files

    if present:
        files += ["-f", PIPELINE_COMPOSE_OVERRIDE]
        logger.info(f"Pipeline: network {PIPELINE_COMPOSE_OVERRIDE_NET} present; applying "
                    f"{PIPELINE_COMPOSE_OVERRIDE}. DB-backed gates can reach the database.")
    else:
        logger.warning(f"Pipeline: network {PIPELINE_COMPOSE_OVERRIDE_NET} not found, so "
                       f"{PIPELINE_COMPOSE_OVERRIDE} is not applied. DB-backed gates will be "
                       f"skipped as environment faults - a green build proves nothing about "
                       f"persistence. Start veriform's stack to change that.")
    return files


async def _trigger_build_pipeline(messages: list, extra_env: Optional[dict] = None, mode_label: str = "Autonomous") -> str:
    """
    Orchestrates the build pipeline:
    1. Extracts conversation files to a unique project folder.
    2. Serializes the conversation for distillation.
    3. Launches the cline-builder Docker container.
    """
    try:
        # 1. Handle direct cloning, but ONLY when the caller asked for it by flag.
        #
        # This used to fire on `"http" in last_msg`, which is not a test for "the
        # user supplied a repository" - it is a test for "the user typed a URL".
        # _handle_clone_command then took the FIRST http-prefixed token in the
        # message as the clone target, so describing the work could abort it:
        #
        #   git clone http://host.docker.internal:8080/  -> Could not resolve host
        #   git clone 'http://localhost:8025)'           -> the Mailpit UI, with
        #                                                   the closing paren
        #
        # Both were mentions inside a sentence, and each one killed the run at
        # the ❌ check below - after the GPU lock had already evicted the model.
        # A prompt that discusses a service by URL is the normal case for this
        # project, not an edge case.
        #
        # Requiring the flag costs nothing: `!clone <url>` is the explicit command
        # for this, and `!build --repo <url>` still works. There is no way to tell
        # a git remote from a URL the user merely referred to, so the fix is to
        # stop guessing rather than to guess more cleverly.
        last_msg = messages[-1].get("content", "").strip()
        if "--repo" in last_msg or "--kb" in last_msg:
            logger.info("Explicit --repo/--kb flag in build command. Triggering clone sync...")
            clone_status = _handle_clone_command(messages)
            if "❌" in clone_status:
                return clone_status

        # 2. Extract files via mover
        # This creates the project folder in ./conversations/
        status_msg = mover.handle_move(messages, open_editor=False)
        target_dir = None
        if "No code snippets" in status_msg:
            # Check if we already have a bound project
            bound_dir = _get_bound_project_dir(messages)
            if bound_dir:
                logger.info(f"No snippets found, but project is bound to {bound_dir}. Proceeding with build.")
                target_dir = bound_dir
            else:
                return f"⚠️ **Build aborted.** {status_msg}"
        else:
            # Extract target_dir from the mover's response
            match = re.search(r"to `([^`]+)`", status_msg)
            if not match:
                # Check if mover returned an explicit error
                if "Error" in status_msg:
                    return f"❌ **Build Aborted.** {status_msg}"
                return f"❌ **Critical Error:** Failed to determine workspace path. {status_msg}"
            target_dir = match.group(1)

        # We already have target_dir from above
        abs_target_dir = os.path.abspath(target_dir)
        
        # Create context directory
        context_dir = os.path.join(abs_target_dir, ".cline_context")
        os.makedirs(context_dir, exist_ok=True)
        conv_file_path = os.path.join(context_dir, "conversation.json")

        # 2. Save conversation for the container
        with open(conv_file_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2)

        # 3. Launch Docker Container (Non-blocking)
        # We mount the SPECIFIC conversation folder as /workspace
        container_name = f"cline-builder-{int(time.time())}"
        project_name = os.path.basename(abs_target_dir)
        compose_files = _compose_files(abs_target_dir)
        # A fresh database for every build: nothing a previous build migrated,
        # seeded or broke carries over. `compose run` starts them again below.
        _reset_ephemeral_services(compose_files)
        cmd = [
            "docker", "compose", *compose_files,
            "--profile", "build", "run", "-d", "--rm",
            "--name", container_name,
            "-v", f"{abs_target_dir}:/workspace",
            "-e", "CONVERSATION_FILE=/workspace/.cline_context/conversation.json",
            "-e", f"PROJECT_NAME={project_name}",
            "-e", f"EXPERT_CTX={DISTILL_CTX}",
            "-e", f"CLINE_CTX={CLINE_CTX}",
            "-e", "ORCHESTRATOR_URL=http://host.docker.internal:8000",
            # Its own name, for the progress events it posts back: a container
            # in another's network namespace does not even have its own hostname.
            "-e", f"BUILD_CONTAINER={container_name}",
        ]
        # A workspace that is a linked git worktree has a `.git` FILE naming its
        # repository's `.git/worktrees/<name>` by absolute host path. Unless that
        # repository is at the same path inside the container, every git command
        # there fails - the build gets no branch of its own, and the safety net's
        # `git init` fallback would scribble on the gitfile. Mount it in place.
        if repo_tools._is_linked_worktree(abs_target_dir):
            common = repo_tools._git_common_dir(abs_target_dir)
            if common:
                cmd += ["-v", f"{common}:{common}"]
        for key, value in (extra_env or {}).items():
            cmd += ["-e", f"{key}={value}"]
        cmd.append("cline-builder")

        # Read the base branch before the container moves off it. Once the build
        # has checked out `agent/build-<ts>`, "the branch we came from" is no
        # longer answerable - the default-branch fallback returns the agent
        # branch itself, which would propose merging it into itself.
        build_base = ""
        try:
            build_base = ship.base_branch(abs_target_dir)
            # A previous build's offer is stale the moment this one starts. A PR
            # still going through the CI gate is not an offer, and survives.
            ship.clear_offer(abs_target_dir)
        except Exception as e:
            logger.warning(f"Could not prepare the build marker: {e}")

        logger.info(f"Launching pipeline command: {' '.join(cmd)}")
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Registered before the monitor starts, not inside it: the monitor
        # sleeps 10s before its first poll, and the builder's own EXIT trap can
        # fire inside that window on a fast failure.
        _live_builds.add(container_name)
        _build_workspaces[container_name] = abs_target_dir
        ship.record_event(abs_target_dir, f"🏗️ Build started: `{container_name}` ({mode_label}).")
        if extra_env and extra_env.get("CI_FIX"):
            # So a restart can find this container and finish the fix's bookkeeping.
            ship.note_fix_container(abs_target_dir, container_name)

        # Launch the Safety Monitor to ensure VRAM is released when container stops/deleted
        asyncio.create_task(_docker_safety_monitor(
            container_name, workspace=abs_target_dir, base_branch=build_base,
            compose_files=compose_files))

        if extra_env and extra_env.get("PIPELINE_MODE") == "distill_only":
            # The caller polls for the architect output and reports to chat itself.
            return container_name

        return (
            f"🔨 **Build pipeline triggered.**\n\n"
            f"- **Workspace:** `conversations/{os.path.basename(target_dir)}`\n"
            f"- **Container:** `{container_name}`\n"
            f"- **Mode:** `{mode_label}`\n"
            f"- **Status:** *Distillation started... Cline will follow.*\n\n"
            f"Check logs with: `docker logs -f {container_name}`\n"
            f"Tip: You can also type `!logs` to view them in chat, or ask me for build insights!"
        )

    except Exception as e:
        logger.error(f"Failed to trigger build: {e}")
        return f"❌ **Build Trigger Failed:** {e}"


# Terminal colour and cursor-control sequences.
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


def _check_build_logs() -> str:
    """Fetches the latest logs from the active or most recent build pipeline."""
    try:
        cmd = "docker ps -a --filter name=cline-builder --format '{{.Names}}' | head -n 1"
        container_name = subprocess.check_output(cmd, shell=True, text=True).strip()
        
        if not container_name:
            return "📭 **No build pipelines found.**"
        
        logs_cmd = ["docker", "logs", "--tail", "50", container_name]
        result = subprocess.run(logs_cmd, capture_output=True, text=True)
        
        logs_output = (result.stdout + "\n" + result.stderr).strip()
        
        # Cline streams its thinking with colour and cursor escapes around every
        # token; in chat they arrived as `␛[0m␛[2m` between words.
        logs_output = _ANSI_ESCAPE_RE.sub("", logs_output)
        if not logs_output:
            logs_output = "[No logs generated yet or container is empty]"
            
        if len(logs_output) > 3000:
            logs_output = "... [truncated]\n" + logs_output[-3000:]
            
        return f"📜 **Latest logs for `{container_name}`:**\n```text\n{logs_output}\n```"
    except Exception as e:
        return f"❌ **Failed to fetch logs:** {e}"


def _check_build_status() -> str:
    """Checks for active or recently completed cline-builder containers."""
    try:
        cmd = ["docker", "ps", "-a", "--filter", "name=cline-builder", "--format", "{{.Names}}\t{{.Status}}\t{{.RunningFor}}"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if not result.stdout.strip():
            return "📭 **No active or recent build pipelines found.**"
        
        lines = result.stdout.strip().split("\n")
        report = ["🔍 **Build Pipeline Status:**", ""]
        for line in lines:
            name, status, age = line.split("\t")
            icon = "🟢" if "Up" in status else "⚪"
            report.append(f"{icon} `{name}`: {status} (Started {age} ago)")
        
        return "\n".join(report)
    except Exception as e:
        return f"❌ **Status Check Failed:** {e}"


async def is_pipeline_active() -> bool:
    """Checks if any cline-builder container is currently running."""
    try:
        # Run docker ps to see if any containers with the name 'cline-builder' are running
        cmd = ["docker", "ps", "--filter", "name=cline-builder", "--filter", "status=running", "--format", "{{.ID}}"]
        # Use asyncio.create_subprocess_exec for non-blocking check
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, _ = await proc.communicate()
        return bool(stdout.strip())
    except Exception as e:
        logger.warning(f"Failed to check pipeline activity: {e}")
        return False


def _record_finished_build(container_name: str, workspace: str, base_branch: str) -> str:
    """
    Write the marker `!ship` reads, without letting git trouble kill the monitor.

    A CI fix build finishing is a different event: its issue is committed or set
    aside, and either the next issue is due ("next") or the round is pushed and
    the CI gate should watch again ("watch"). Returns "" otherwise.
    """
    if not workspace:
        return ""
    try:
        marker = ship.read_marker(workspace)
        if marker and marker.get("state") == ship.STATE_FIXING:
            state = ship.fix_build_finished(workspace)
            if state == ship.STATE_FIXING:
                return "next"
            return "watch" if state in ship.WATCHED_STATES else ""
        ship.record_build_complete(workspace, container=container_name, base=base_branch)
    except Exception as e:
        logger.warning(f"[Safety Monitor] Could not record the finished build: {e}")
    return ""


async def _launch_next_ci_fix(workspace: str) -> None:
    """
    Start the build for the CI fix queue's next issue.

    There is no chat turn to take messages from: the round runs unattended
    after `!approve`. The conversation the previous issue's build was given is
    on disk, and only its last message - that issue's instruction - changes.
    """
    try:
        request = await asyncio.to_thread(ship.next_fix_request, workspace)
        if not request:
            return
        instruction, fix_env = request
        conv_path = os.path.join(workspace, ".cline_context", "conversation.json")
        with open(conv_path, "r", encoding="utf-8") as f:
            messages = json.load(f)
        if messages and str(messages[-1].get("content", "")).startswith("!build Fix CI issue"):
            messages = messages[:-1]
        label = ship.fix_queue_progress(workspace)
        logger.info(f"[CI Gate] {label}")
        reply = await _trigger_build_pipeline_safe(
            messages + [{"role": "user", "content": instruction}],
            extra_env={**fix_env, "CI_FIX": "1"},
            mode_label=f"CI fix — {label}"[:120],
            skip_cooldown=True,
        )
        if "Build pipeline triggered" not in reply:
            logger.error(f"[CI Gate] Next issue's build did not start: {reply[:300]}")
            await asyncio.to_thread(ship.fix_launch_failed, workspace, reply)
            _start_ci_watch_if_due(workspace)
    except Exception as e:
        logger.error(f"[CI Gate] Could not start the next issue's build: {e}")
        await asyncio.to_thread(ship.fix_launch_failed, workspace, str(e))
        _start_ci_watch_if_due(workspace)


# One CI watcher per workspace, so `!ship status`, a restart and a fix build
# finishing can all ask for one without polling GitHub twice over.
_ci_watchers: dict = {}

# Consecutive poll exceptions before a watcher gives up. `ship.advance` absorbs
# gh trouble itself, so reaching this is a bug, and spinning on it forever is not
# a better outcome than `!ship watch`.
CI_WATCH_MAX_ERRORS = 10


def _start_ci_watch(workspace: str) -> None:
    workspace = os.path.abspath(workspace)
    task = _ci_watchers.get(workspace)
    if task and not task.done():
        return
    _ci_watchers[workspace] = asyncio.create_task(_ci_watch(workspace))


async def _ci_watch(workspace: str) -> None:
    """Drive ship.advance until the CI gate leaves the states it can wait in."""
    logger.info(f"[CI Gate] Watching {workspace}")
    errors = 0
    try:
        while True:
            try:
                state = await asyncio.to_thread(ship.advance, workspace)
                errors = 0
            except Exception as e:
                errors += 1
                logger.error(f"[CI Gate] Poll failed for {workspace} ({errors}): {e}")
                if errors >= CI_WATCH_MAX_ERRORS:
                    break
                state = ship.STATE_AWAITING_CHECKS
            if state not in ship.WATCHED_STATES:
                logger.info(f"[CI Gate] {workspace}: {state or 'no marker'}. Watcher done.")
                break
            await asyncio.sleep(ship.ci_limits()["ci_gate_poll_secs"])
    except asyncio.CancelledError:
        logger.info(f"[CI Gate] Watcher for {workspace} cancelled.")
        return
    # Whoever polled last, a merge that went green has queued its documentation.
    _start_docs_if_due(workspace)


def _resume_ci_gate() -> None:
    """
    Pick the CI gate back up after a restart.

    A watched state needs its watcher back. A fix build needs its container
    monitor back: that monitor is the only thing that pushes the fix when the
    container exits, and it died with the previous process.
    """
    for workspace, state, marker in ship.watched_workspaces("conversations"):
        if state in ship.WATCHED_STATES:
            _start_ci_watch(workspace)
        elif state == ship.STATE_FIXING and marker.get("container"):
            logger.info(f"[CI Gate] Re-attaching to fix build {marker['container']}")
            _live_builds.add(marker["container"])
            _build_workspaces[marker["container"]] = workspace
            asyncio.create_task(_docker_safety_monitor(
                marker["container"], workspace=workspace,
                compose_files=_compose_files(workspace)))


def _ci_failure_waiting(messages: list) -> bool:
    """True when `!approve` should mean "fix the CI failure", not "build the design"."""
    project_dir = _get_bound_project_dir(messages)
    if not project_dir:
        return False
    marker = ship.read_marker(project_dir)
    return bool(marker) and marker.get("state") == ship.STATE_CI_FAILED


def _start_ci_watch_if_due(project_dir: str) -> None:
    marker = ship.read_marker(project_dir)
    if marker and marker.get("state") in ship.WATCHED_STATES:
        _start_ci_watch(project_dir)


async def _launch_ci_fix(project_dir: str, messages: list, widen: bool = False) -> str:
    """
    The `!approve` for a CI failure: plan the fix queue and start its first build.

    Shared by the chat command and the Jira runner. "Build pipeline triggered"
    in the reply means the build started; anything else is a refusal.
    """
    instruction, fix_env, refusal = await asyncio.to_thread(
        ship.ci_fix_request, project_dir, widen)
    if refusal:
        return refusal
    # The fix is a `!build` of the failure document, appended for the
    # container only: OpenWebUI's history never sees this message.
    fix_msg = await _trigger_build_pipeline_safe(
        messages + [{"role": "user", "content": instruction}],
        extra_env={**fix_env, "CI_FIX": "1"},
        mode_label="CI fix (approved)",
        skip_cooldown=True,
    )
    if "Build pipeline triggered" not in fix_msg:
        ship.abort_fix(project_dir)
    else:
        fix_msg += ("\n\nOne build per issue: "
                    + ship.fix_queue_progress(project_dir)
                    + ". Each fixed issue is committed before the next starts; "
                    "a failed one is set aside as a diff. When every issue has had "
                    "its build, the fixes are pushed and merged only once CI "
                    "passes. `!ship status` shows the queue.")
    return fix_msg


# =============================================================================
# JIRA STORY RUNNER (`!jira`)
# =============================================================================
#
# jira_runner.StoryRun decides what happens; this adapter is how it happens. It
# drives the same functions the chat commands do, so a subtask goes through the
# design gate, the build, `!ship confirm` and the CI gate exactly as one pasted
# by hand would. One run at a time: there is one GPU, and the runner's whole
# point is that subtasks are delivered strictly in order.

_jira_task: asyncio.Task | None = None
_jira_run = None
# How long the runner waits for the design container to exit before building.
JIRA_DESIGN_EXIT_WAIT_SECS = 300
# How long a Jira design pass may run in all. The chat gate gives up at
# DESIGN_REVIEW_TIMEOUT_STREAMING because a person is waiting on the reply; the
# runner is not, and treating "still running" as "no design" started a second
# architect container beside the first, on one GPU and one workspace.
JIRA_DESIGN_MAX_SECS = int(os.environ.get("JIRA_DESIGN_MAX_SECS", "10800"))
JIRA_DESIGN_POLL_SECS = 10
# The heading distill.py (ABORT_MARKER) puts on a design pass that could not run.
DESIGN_ABORT_MARKER = "## ❌ ABORTED — the pass could not run"


async def _wait_for_container_exit(name: str, limit: float) -> bool:
    """True once `name` is no longer running; False if it still is after `limit`."""
    deadline = time.time() + max(0.0, limit)
    while await _container_is_running(name):
        if time.time() > deadline:
            logger.warning(f"[Jira] {name} still running after {limit:.0f}s.")
            return False
        await asyncio.sleep(JIRA_DESIGN_POLL_SECS)
    return True


async def _wait_for_builds_to_finish(limit: float) -> bool:
    """True once no build is live (each monitor has finished its cleanup)."""
    deadline = time.time() + limit
    while _live_builds:
        if time.time() > deadline:
            logger.warning(f"[Jira] Still live after {limit:.0f}s: "
                           f"{', '.join(sorted(_live_builds))}. Building anyway.")
            return False
        await asyncio.sleep(2)
    return True


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class _OrchestratorEngine(jira_runner.Engine):
    def __init__(self, workspace: str):
        self.workspace = os.path.abspath(workspace)

    async def design(self, messages: list, pass_key: str):
        final = ""
        # streaming=True for the long budget: nobody is waiting on a socket here.
        started = time.time()
        async for is_final, text in _run_design_review(messages, pass_key, streaming=True):
            if is_final:
                final = text
        still = re.search(r"pass is still running\*\* \(`(cline-builder-\d+)`\)", final or "")
        if still:
            name = still.group(1)
            if not await _wait_for_container_exit(name, JIRA_DESIGN_MAX_SECS - (time.time() - started)):
                # Stop it rather than leave it: the runner's retry would start
                # another pass beside it otherwise.
                await asyncio.to_thread(subprocess.run, ["docker", "stop", name],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return None, (f"⏱️ The {pass_key} pass ran past {JIRA_DESIGN_MAX_SECS}s "
                              f"(`{name}`) and was stopped.")
        # A person reads the design before `!approve`, and by then the design
        # container has exited and its monitor has cleaned up. Wait for the
        # same, so the build never starts beside a container that is still
        # shutting down.
        await _wait_for_builds_to_finish(JIRA_DESIGN_EXIT_WAIT_SECS)
        path = _design_review_path(messages, pass_key)
        try:
            document = (await asyncio.to_thread(_read_text, path)).strip()
        except (OSError, TypeError):
            return None, final
        # An aborted pass still writes its document: a report that the model
        # could not be reached or timed out. A person reading that would run
        # `!architect` again, never `!approve` it.
        if DESIGN_ABORT_MARKER in document:
            return None, document
        if not document or _is_unverified(document):
            return None, final
        return document, final

    async def use_design(self, messages: list, pass_key: str, document: str) -> None:
        # Leave the workspace as the review gate would: every design document
        # archived, every other pass's saved result gone (entrypoint.sh's
        # non-resume `rm -f distill_*.md`), and the gate's marker naming the pass.
        # Otherwise the resume build would reuse an engineer or safety pass saved
        # for the previous subtask.
        await asyncio.to_thread(_install_design_document, messages, pass_key, document)

    async def build(self, messages: list, pass_key: str):
        reply = await _trigger_build_pipeline_safe(
            messages,
            extra_env={"DISTILL_RESUME": "1", "DISTILL_DESIGN_PASS": pass_key},
            mode_label=f"Jira (auto-approved {_DESIGN_PASS_UI[pass_key]['noun']})",
            skip_cooldown=True,
        )
        match = re.search(r"cline-builder-\d+", reply)
        if "Build pipeline triggered" not in reply or not match:
            return None, reply
        return match.group(0), reply

    async def container_running(self, name: str) -> bool:
        return await _container_is_running(name)

    def read_marker(self):
        return ship.read_marker(self.workspace)

    def build_passed_gates(self) -> bool:
        return ship.build_passed_gates(self.workspace)

    def ship(self, title: str):
        proposal = ship.propose(self.workspace, title)
        if not ship.read_marker(self.workspace) or "Ready to ship" not in proposal:
            return False, proposal
        reply = ship.confirm(self.workspace)
        _start_ci_watch_if_due(self.workspace)
        return ship.in_flight(ship.read_marker(self.workspace)), reply

    def watch_ci(self) -> None:
        _start_ci_watch_if_due(self.workspace)

    async def fix_ci(self, messages: list):
        reply = await _launch_ci_fix(self.workspace, messages)
        return "Build pipeline triggered" in reply, reply

    def note(self, text: str) -> None:
        ship.record_event(self.workspace, text)

    def merged_pr(self, key: str) -> dict:
        return ship.merged_pr_for(self.workspace, key)

    def rewatch(self) -> None:
        ship.resume_watch(self.workspace)
        _start_ci_watch_if_due(self.workspace)

    def lost_branch(self, container: str) -> str:
        return ship.lost_branch(self.workspace, container)

    def stop_reason(self, container: str) -> str:
        """The design passes' blockers, when this container stopped on them."""
        if not ship.build_stopped(self.workspace, container):
            return ""
        path = os.path.join(self.workspace, ".cline_context", "distill_blockers.md")
        try:
            return _read_text(path).strip()
        except OSError:
            return ""


def _jira_running() -> bool:
    return _jira_task is not None and not _jira_task.done()


def _jira_status(project_dir: str | None) -> str:
    state = (_jira_run.state if _jira_run else None) or (
        jira_runner.read_run_state(project_dir) if project_dir else None)
    if not state:
        return ("🎫 **No Jira run yet.**\n\n"
                "- **Preview a Story:** `!jira plan KAN-123`\n"
                "- **Deliver it:** `!jira KAN-123`")
    live = "running" if _jira_running() else state.get("status", "?")
    lines = [f"🎫 **{state.get('story')}: {live}**", ""]
    if state.get("current"):
        lines.append(f"- **Current:** `{state['current']}` ({state.get('phase') or '?'})")
    lines.append(f"- **Delivered:** {', '.join(state.get('done') or []) or 'nothing yet'}")
    if state.get("waiting_on"):
        lines.append(f"- **Waiting on a person:** `{state['waiting_on']}`. Move it to Done "
                     f"when it is done, then `!jira {state.get('story')}` carries on.")
    elif state.get("reason"):
        lines.append(f"- **Why it stopped:** {state['reason'][:600]}")
    lines += ["", "- **Stop after the current step:** `!jira stop`",
              "- **CI gate detail:** `!ship status`"]
    return "\n".join(lines)


async def _handle_jira_command(messages: list, rest: str) -> str:
    global _jira_task, _jira_run
    project_dir = _get_bound_project_dir(messages)
    words = rest.split()
    verb = words[0].lower() if words else "status"

    if verb == "status":
        return _jira_status(project_dir)

    if verb == "stop":
        if not _jira_running():
            return "🎫 **No Jira run is in progress.**"
        _jira_task.cancel()
        return ("⏹️ **Jira run stopped.** No further subtask will start. A build or CI "
                "gate already running carries on: `!status`, `!ship status`, or `!stop` "
                "to kill the build container.")

    plan_only = verb == "plan"
    key = (words[1] if plan_only and len(words) > 1 else words[0]).upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]+-\d+", key):
        return (f"⚠️ **`{key}` is not an issue key.**\n\n"
                f"- `!jira KAN-123` delivers that Story's subtasks\n"
                f"- `!jira plan KAN-123` shows what it would do\n"
                f"- `!jira status`, `!jira stop`")

    try:
        client = await asyncio.to_thread(jira_client.JiraClient)
        story = await asyncio.to_thread(client.issue, key)
        subtasks = [] if story["is_subtask"] else await asyncio.to_thread(client.children, key)
    except (jira_client.JiraError, jira_auth.JiraAuthError) as e:
        return f"❌ **Could not read `{key}` from Jira.**\n\n{e}"

    plan = jira_runner.unit_plan(story, subtasks)
    preview = jira_runner.plan_text(story, plan, client.browse_url)
    if plan_only:
        return f"🎫 **Plan for {key}** — nothing has been started.\n\n{preview}\n\n" \
               f"- **Deliver it:** `!jira {key}`"

    if not project_dir:
        return ("⚠️ **No project bound to this conversation.** Dave builds in the "
                "repository this chat is bound to: `!clone <repo-url>` first.")
    if _jira_running():
        return (f"🎫 **Already running {_jira_run.story_key}.** One Story at a time. "
                f"`!jira status`, or `!jira stop` first.")
    if await is_pipeline_active():
        return "⏳ **A build is running.** Start the Jira run once it finishes (`!status`)."

    anchor = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    _jira_run = jira_runner.StoryRun(client, _OrchestratorEngine(project_dir), key, anchor)
    refusal = _jira_run._refuse(story)
    if refusal:
        return refusal

    async def _run_and_report(run):
        result = await run.run()
        ship.record_event(os.path.abspath(project_dir), result)
        logger.info(f"[Jira] {run.story_key}: {result[:200]}")

    _jira_task = asyncio.create_task(_run_and_report(_jira_run))
    return (f"🎫 **Delivering {key}, one subtask at a time.**\n\n{preview}\n\n"
            f"Each design is approved automatically when it passes the existing gates; "
            f"each PR merges only once CI is green. The first failure stops the Story "
            f"and is commented on its subtask in Jira.\n\n"
            f"- **Where it is:** `!jira status`\n"
            f"- **Stop:** `!jira stop`")


# =============================================================================
# LIVING DOCUMENTATION (`!docs`)
# =============================================================================
#
# docs_writer does the work; this starts it, one run per workspace at a time. It
# uses neither the GPU nor the workspace's files, so it runs beside a build.

_docs_tasks: dict = {}


def _docs_running(workspace: str) -> bool:
    task = _docs_tasks.get(os.path.abspath(workspace))
    return bool(task) and not task.done()


def _start_docs_if_due(workspace: str) -> None:
    workspace = os.path.abspath(workspace)
    if docs_writer.pending(workspace) and not _docs_running(workspace):
        _docs_tasks[workspace] = asyncio.create_task(_write_docs(workspace))


async def _write_docs(workspace: str) -> None:
    # A merge that lands during a run queues itself, and is taken here next.
    while docs_writer.pending(workspace):
        result = await asyncio.to_thread(docs_writer.run, workspace)
        ship.record_event(workspace, result, limit=4000)
        logger.info(f"[Docs] {workspace}: {result[:200]}")


async def _handle_docs_command(project_dir: str | None, rest: str) -> str:
    if not project_dir:
        return "⚠️ **No project bound.** Run `!clone <repo-url>` first."
    verb, _, argument = rest.partition(" ")
    verb = verb.lower()

    if verb == "status":
        return docs_writer.status(project_dir, _docs_running(project_dir))

    if verb == "off":
        return ("📚 **Documentation is off for this project.** The pages stay as they are."
                if docs_writer.unbind(project_dir) else
                docs_writer.status(project_dir, False))

    if verb == "bind":
        page_id = confluence_client.page_id_from(argument)
        if not page_id:
            return ("⚠️ **Which page?** Open it in Confluence and copy the full address: "
                    "`!docs bind https://<site>.atlassian.net/wiki/spaces/…/pages/123456/…`")
        try:
            client = await asyncio.to_thread(confluence_client.ConfluenceClient)
            page = await asyncio.to_thread(client.page, page_id)
        except (confluence_client.ConfluenceError, jira_auth.JiraAuthError) as e:
            return f"❌ **Could not read that page.** {e}"
        docs_writer.bind(project_dir, page)
        return (f"📚 **Documentation will live under [{page['title']}]({page['url']}).**\n\n"
                f"Every change that merges and goes green now updates the pages directly "
                f"under it. Claude reads the merged source to do so.\n\n"
                f"- **Write the first set now:** `!docs`\n"
                f"- **Where it is:** `!docs status`\n"
                f"- **Turn it off:** `!docs off`")

    if verb not in ("", "full"):
        return (f"⚠️ **`{verb}` is not a `!docs` command.**\n\n"
                f"- `!docs` brings the pages up to date with the default branch\n"
                f"- `!docs full` goes over the whole project again\n"
                f"- `!docs bind <page address>`, `!docs status`, `!docs off`")

    if not docs_writer.read_state(project_dir).get("page_id"):
        return docs_writer.status(project_dir, False)
    try:
        sha = await asyncio.to_thread(docs_writer.latest_commit, project_dir)
    except docs_writer.DocsError as e:
        return f"❌ **Nothing started.** {e}"
    docs_writer.queue(project_dir, sha, full=verb == "full")
    _start_docs_if_due(project_dir)
    return (f"📚 **Documenting `{sha[:7]}`.** Claude is reading the project; the result is "
            f"shown above your next reply. `!docs status` says where it is.")


# How long the safety monitor waits for a just-launched build container to
# exist, and how often it checks meanwhile. See _docker_safety_monitor.
SAFETY_MONITOR_STARTUP_SECS = 20
SAFETY_MONITOR_STARTUP_POLL_SECS = 1


async def _docker_safety_monitor(container_name: str, workspace: str = "",
                                 base_branch: str = "", compose_files: Optional[list] = None):
    """
    Background task that monitors a specific Docker container.
    When the container stops, it automatically triggers a VRAM cleanup.

    It is also the only place that learns a build has finished. The container is
    launched detached and the chat turn returns immediately, so nothing else in
    the process ever sees the exit - which is why the branch it leaves behind
    used to be invisible until the user went looking for it with git.
    """
    logger.info(f"[Safety Monitor] Starting monitor for {container_name}")
    try:
        # Wait for the container to exist before judging it. `compose run -d` is
        # launched fire-and-forget, and with the ephemeral overrides compose does
        # not create the build container until its Postgres and Redis pass their
        # health checks - so for the first few seconds "no such container" means
        # "not created yet", not "exited and removed". Poll until it appears, and
        # fall through to the main loop (which reads a still-missing container as
        # vanished) only once the startup window has passed.
        startup_deadline = time.time() + SAFETY_MONITOR_STARTUP_SECS
        while time.time() < startup_deadline:
            proc = await asyncio.create_subprocess_exec(
                "docker", "inspect", "-f", "{{.State.Running}}", container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.wait()
            if proc.returncode == 0:
                break
            await asyncio.sleep(SAFETY_MONITOR_STARTUP_POLL_SECS)

        while True:
            # Check container status
            proc = await asyncio.create_subprocess_exec(
                "docker", "inspect", "-f", "{{.State.Running}}", container_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            
            if proc.returncode != 0:
                # Container likely deleted or vanished
                logger.info(f"[Safety Monitor] Container {container_name} vanished. Releasing VRAM.")
                if workspace:
                    ship.record_event(workspace, f"⏹️ Build container `{container_name}` ended.")
                action = await asyncio.to_thread(
                    _record_finished_build, container_name, workspace, base_branch)
                if action == "watch":
                    _start_ci_watch(workspace)
                _live_builds.discard(container_name)
                await _release_ephemeral_services(container_name, compose_files or [])
                await shutdown_expert()
                if action == "next":
                    # After the cleanup above: the next build takes the GPU lock
                    # and loads its own model, as any build does.
                    asyncio.create_task(_launch_next_ci_fix(workspace))
                break
            
            status = stdout.decode().strip().lower()
            if status == "false":
                logger.info(f"[Safety Monitor] Container {container_name} stopped. Releasing VRAM.")
                if workspace:
                    ship.record_event(workspace, f"⏹️ Build container `{container_name}` ended.")
                action = await asyncio.to_thread(
                    _record_finished_build, container_name, workspace, base_branch)
                if action == "watch":
                    _start_ci_watch(workspace)
                _live_builds.discard(container_name)
                await _release_ephemeral_services(container_name, compose_files or [])
                await shutdown_expert()
                if action == "next":
                    # After the cleanup above: the next build takes the GPU lock
                    # and loads its own model, as any build does.
                    asyncio.create_task(_launch_next_ci_fix(workspace))
                break
                
            # Wait before next poll
            await asyncio.sleep(10)
            
    except asyncio.CancelledError:
        logger.info(f"[Watchdog] Monitor for {container_name} cancelled.")
    except Exception as e:
        logger.error(f"[Watchdog] Error monitoring {container_name}: {e}")
    finally:
        # A monitor that died owes the engine its deregistration. Leaving the
        # name behind would pin the expert awake for the life of the process -
        # the opposite failure to the one above, and just as quiet.
        _live_builds.discard(container_name)
        _build_workspaces.pop(container_name, None)


async def _trigger_build_pipeline_safe(
    messages: list,
    extra_env: Optional[dict] = None,
    mode_label: str = "Autonomous",
    skip_cooldown: bool = False,
) -> str:
    """
    Triggers the build pipeline while ensuring VRAM is cleared and
    waiting for any active LLM tasks to finish.
    Includes a cooldown to prevent duplicate triggers from client retries.
    """
    global _last_build_trigger_time, vram_locked
    current_time = time.time()
    # The cooldown guards against client retries firing the same build twice.
    # An approve following a review gate is a deliberate second trigger, so it opts out.
    if not skip_cooldown and current_time - _last_build_trigger_time < 10:
        logger.warning("Duplicate build trigger ignored (cooldown).")
        return "⚠️ **Build already starting.** Please wait a few seconds for the status update."

    _last_build_trigger_time = current_time

    async with gpu_lock:
        logger.info("Acquired GPU lock for pipeline trigger. Clearing VRAM...")
        # Protect VRAM from periodic cleanup while build runs
        vram_locked = True
        
        # Don't kill the Expert if it is a managed llama.cpp process
        # This prevents the 'Network unreachable' error when the container starts
        expert_cfg = _resolve_config(EXPERT_MODEL)
        if not _is_resident_provider(expert_cfg):
            # If the build's first pass wants this same model, evicting it here just
            # forces the pipeline to reload ~17GB it already had. Leave it resident.
            first_pass_model = _get_first_pass_model()
            if first_pass_model and first_pass_model == EXPERT_MODEL:
                logger.info(f"Keeping {EXPERT_MODEL} resident; the build's first pass uses it.")
            else:
                await verified_unload(EXPERT_MODEL)
            
        # Router and ComfyUI should always be cleared as they are small/fast to reload
        await verified_unload(ROUTER_MODEL)
        await free_comfyui()
        
        # Now trigger the actual command
        return await _trigger_build_pipeline(messages, extra_env=extra_env, mode_label=mode_label)


# Observed architect passes run 5-6 min. Kept under the router's 700s forward
# timeout (router.py) so a slow pass reports back in chat instead of 502-ing.
#
# A bugfix pass can legitimately exceed this: it re-runs itself once per failed
# reproduction. That degrades correctly rather than failing - the wait ends, the
# container keeps working, and the reply says to come back with `!review`.
DESIGN_REVIEW_TIMEOUT = 680

# ...which is what a measured bugfix run then did: 130s pass 1, 21s blocker
# resolution, 294s on the evidence re-run, then two more attempts behind failed
# reproductions - over 20 minutes against an 11-minute wait. The gate always
# returned "still running", so the reviewable diagnosis and its `!approve`
# prompt never appeared in the turn that asked for them.
#
# The fix is not a bigger number. router.py forwards with httpx.Timeout(700.0),
# and for a STREAMING response that is the read timeout BETWEEN CHUNKS, not a
# total duration - so a stream that says something every few seconds can run as
# long as it likes, while a silent one dies at 700s however large this constant
# is. A non-streaming client has no such escape and must stay under it.
#
# Hence two budgets. The streaming path is bounded by how long a bugfix pass can
# honestly take; the blocking path is bounded by the router.
DESIGN_REVIEW_TIMEOUT_STREAMING = {
    "architect": 1800,   # one call, but a cold 27B load and a long context
    "bugfix": 2700,      # up to 3 repro attempts, each a full pass plus a 300s run
}

# How often the document is checked for. Bounds how promptly a finished pass is
# noticed, and is the granularity of everything else in the loop - nothing can be
# emitted more often than this.
DESIGN_REVIEW_POLL_SECS = 2

# How often the streaming gate emits something. Only has to beat the smallest
# read timeout in the chain (700s at the router, less in some browsers), so this
# is deliberately far below it - the cost of a keepalive is one empty chunk.
DESIGN_REVIEW_HEARTBEAT_SECS = 10

# How often the container is asked whether it is still alive. `docker inspect`
# is a subprocess, so this is slower than the file poll it accompanies.
DESIGN_REVIEW_LIVENESS_SECS = 10

# A container that has exited without writing its document is finished, and no
# amount of further waiting changes that. The old loop polled for the file only,
# so a pass that died in the first 30 seconds still held the turn for the full
# 680s and then reported "still running" - a wrong answer, slowly. Death is now
# a reason to stop, with one caveat handled at the call site: a container can
# exit microseconds AFTER writing the document, so the file is always re-checked
# before a dead container is called a failure.
DESIGN_REVIEW_DEATH_GRACE_SECS = 3

# Pass 1 of distillation, and the two ways to ask for it. `!architect` designs
# new structure; `!bugfix` removes one defect. Must match distill.py's
# DESIGN_PASSES - the orchestrator picks the value, distill.py validates it.
DESIGN_PASSES = ("architect", "bugfix")
DEFAULT_DESIGN_PASS = "architect"

# distill.py's UNVERIFIED banners. A bugfix document wearing UNVERIFIED_MARKER is
# a diagnosis of something nothing was observed to do; an architect document
# wearing UNCITED_MARKER relies on code that, checked against the workspace, does
# not say what the design quotes (architect.md R22). Every gate tests for the
# shared prefix, so `!approve` and the Jira design gate refuse both.
UNVERIFIED_PREFIX = "## ⚠ UNVERIFIED —"
UNVERIFIED_MARKER = f"{UNVERIFIED_PREFIX} the declared reproduction did not fail as described"
UNCITED_MARKER = f"{UNVERIFIED_PREFIX} the design relies on code that does not say what it claims"


def _is_unverified(text: str) -> bool:
    return UNVERIFIED_PREFIX in (text or "")

_DESIGN_PASS_UI = {
    "architect": {
        "command": "!architect",
        "title": "🏗️ **Proposed Architecture**",
        "subtitle": "*review before building*",
        "noun": "architecture",
        "label": "Architect",
    },
    "bugfix": {
        "command": "!bugfix",
        "title": "🩺 **Diagnosis & Fix Plan**",
        "subtitle": "*review before fixing*",
        "noun": "diagnosis",
        "label": "Bugfix",
    },
}


def _design_pass_marker_path(messages: list) -> Optional[str]:
    """Path to the record of which design pass this project's last gate ran."""
    project_dir = _get_bound_project_dir(messages)
    if not project_dir:
        return None
    return os.path.join(os.path.abspath(project_dir), ".cline_context", ".design_pass")


def _write_design_pass(messages: list, pass_key: str) -> None:
    """
    Record the design pass a gate just ran, for `!approve` and `!review` to read.

    `!approve` runs in a separate container invocation and has to know which pass
    1 to resume. Every gate writes this, not just the new one: a marker only
    `!bugfix` maintained would go stale the moment you ran `!architect` next, and
    `!approve` would resume last week's diagnosis instead of today's design.
    """
    path = _design_pass_marker_path(messages)
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(pass_key)
    except Exception as e:
        logger.warning(f"Could not record the design pass: {e}")


def _install_design_document(messages: list, pass_key: str, document: str) -> None:
    """Write `document` as `pass_key`'s approved design, as if the gate had run."""
    path = _design_review_path(messages, pass_key)
    if not path:
        raise RuntimeError("no project directory is bound to this conversation")
    for key in DESIGN_PASSES:
        _archive_design_document(messages, key)
    context = os.path.dirname(path)
    os.makedirs(context, exist_ok=True)
    for name in os.listdir(context):
        if name.startswith("distill_") and name.endswith(".md"):
            os.remove(os.path.join(context, name))
    _write_design_pass(messages, pass_key)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(document)
    os.replace(tmp, path)


def _read_design_pass(messages: list) -> str:
    """The design pass the last gate ran, defaulting to the architect."""
    path = _design_pass_marker_path(messages)
    if not path or not os.path.exists(path):
        return DEFAULT_DESIGN_PASS
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = f.read().strip().lower()
    except Exception:
        return DEFAULT_DESIGN_PASS
    return value if value in DESIGN_PASSES else DEFAULT_DESIGN_PASS


def _design_review_path(messages: list, pass_key: str) -> Optional[str]:
    """Path to a design pass's output for the conversation's bound project."""
    project_dir = _get_bound_project_dir(messages)
    if not project_dir:
        return None
    return os.path.join(os.path.abspath(project_dir), ".cline_context",
                        f"distill_{pass_key}.md")


# --- Design document archive ---------------------------------------------------
#
# Every gate run clears BOTH design documents before it starts, so a sibling left
# by the other gate can never be one mis-read `.design_pass` away from being
# built. That is a real safety property and it stays. What it also did was delete
# things: an `!architect` run destroyed a `!bugfix` diagnosis that had cost 20
# minutes of GPU and carried a VERIFIED reproduction, with no way back.
#
# So the clear step archives rather than deletes. Two constraints shape where.
#
# 1. entrypoint.sh runs `rm -f /workspace/.cline_context/distill_*.md` on every
#    non-resume run — which is every !architect, !bugfix and !build. The obvious
#    name, `distill_bugfix.prev.md`, MATCHES that glob: it would look correct in
#    review and be silently destroyed by the container on the next gate run.
#    Verified by running the glob against candidate names. A subdirectory cannot
#    match it, and cannot be reached by _design_review_path either, which only
#    ever builds `distill_<pass>.md`.
# 2. `.cline_context/` is already gitignored, so this adds no repo noise.
#
# Timestamped rather than a single `.prev` so a second gate run cannot overwrite
# the one copy that mattered.
DESIGN_ARCHIVE_DIR = "design_archive"

# Copies kept per pass. Bounded, so a run of repeated gate invocations does not
# turn the directory into a junk drawer.
DESIGN_ARCHIVE_KEEP = 5


def _design_archive_dir(messages: list) -> Optional[str]:
    """Directory holding superseded design documents, or None if unbound."""
    project_dir = _get_bound_project_dir(messages)
    if not project_dir:
        return None
    return os.path.join(os.path.abspath(project_dir), ".cline_context",
                        DESIGN_ARCHIVE_DIR)


def _archived_designs(messages: list, pass_key: str) -> list:
    """Archived copies of one pass, newest first."""
    archive = _design_archive_dir(messages)
    if not archive or not os.path.isdir(archive):
        return []
    prefix = f"{pass_key}-"
    try:
        names = [n for n in os.listdir(archive)
                 if n.startswith(prefix) and n.endswith(".md")]
    except OSError:
        return []
    paths = [os.path.join(archive, n) for n in names]
    return sorted(paths, key=lambda p: os.path.getmtime(p), reverse=True)


def _archive_design_document(messages: list, pass_key: str) -> Optional[str]:
    """
    Move a pass's current document into the archive. Returns the archive path.

    Falls back to DELETING on any failure. The caller's contract is "this file is
    no longer live"; keeping it is a convenience and losing the safety property
    would be a worse bug than the one this exists to fix, so recoverability is
    never allowed to win over removal.
    """
    live = _design_review_path(messages, pass_key)
    if not live or not os.path.exists(live):
        return None

    archive = _design_archive_dir(messages)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    try:
        os.makedirs(archive, exist_ok=True)
        dest = os.path.join(archive, f"{pass_key}-{stamp}.md")
        # A second archive inside the same second must not clobber the first.
        suffix = 1
        while os.path.exists(dest):
            dest = os.path.join(archive, f"{pass_key}-{stamp}-{suffix}.md")
            suffix += 1
        os.replace(live, dest)
    except Exception as e:
        logger.warning(f"Could not archive previous {pass_key} document ({e}); "
                       f"deleting it instead so it cannot be built.")
        try:
            os.remove(live)
        except Exception as e2:
            logger.warning(f"Could not remove previous {pass_key} document: {e2}")
        return None

    for stale in _archived_designs(messages, pass_key)[DESIGN_ARCHIVE_KEEP:]:
        try:
            os.remove(stale)
        except OSError:
            pass
    return dest


def _restore_design_document(messages: list, pass_key: str) -> str:
    """
    Bring the newest archived document for `pass_key` back as the live one.

    Restoring the file is only half the job. `!approve` resumes whichever pass
    `.design_pass` names, so a restored diagnosis with the marker still reading
    "architect" builds the wrong thing - which is precisely the manual workaround
    this replaces, and the half people forget.

    Whatever is currently live is archived first. Otherwise restoring bugfix
    while an architect document sits beside it recreates the two-live-documents
    state the clear step exists to prevent.
    """
    ui = _DESIGN_PASS_UI[pass_key]
    live = _design_review_path(messages, pass_key)
    if not live:
        return "⚠️ **No project bound to this conversation.**"

    archives = _archived_designs(messages, pass_key)
    if not archives:
        others = [k for k in DESIGN_PASSES
                  if k != pass_key and _archived_designs(messages, k)]
        hint = (f"\n\nThere is an archived {_DESIGN_PASS_UI[others[0]]['noun']} though — "
                f"`!restore {others[0]}`.") if others else ""
        return (f"📭 **Nothing archived for `{pass_key}`.**\n\n"
                f"A document is archived when a gate run displaces it. Run "
                f"`{ui['command']}` to generate one.{hint}")

    newest = archives[0]
    for key in DESIGN_PASSES:
        _archive_design_document(messages, key)

    try:
        os.replace(newest, live)
    except Exception as e:
        return f"❌ **Could not restore the {ui['noun']}:** {e}"

    _write_design_pass(messages, pass_key)
    when = time.strftime("%H:%M:%S on %d %b", time.localtime(os.path.getmtime(live)))
    return (
        f"♻️ **{ui['label']} {ui['noun']} restored** (archived at {when}).\n\n"
        f"`.design_pass` is set back to `{pass_key}`, so `!approve` will build "
        f"this one.\n"
        f"- **Review it:** `!review`\n"
        f"- **Build it:** `!approve`"
    )


def _distill_status_path(messages: list) -> Optional[str]:
    """Path to the progress line distill.py rewrites at each phase boundary."""
    project_dir = _get_bound_project_dir(messages)
    if not project_dir:
        return None
    return os.path.join(os.path.abspath(project_dir), ".cline_context", "distill_status")


def _read_distill_status(messages: list) -> str:
    """
    The pass's current phase, or "" if it has not written one yet.

    Reported to the user, never used to decide whether the pass is alive.
    update_status() is called at phase boundaries only - never during inference -
    so the longest HEALTHY silence is a reproduction timeout (300s) followed by a
    full re-run (~560s at 16k tokens). An idle timer over this file would need to
    tolerate ~860s of nothing to avoid killing a working pass, which is worse
    than the fixed wait it would replace. Liveness comes from the container.
    """
    path = _distill_status_path(messages)
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


async def _container_is_running(container_name: str) -> bool:
    """
    True while the build container is alive.

    A `--rm` container is removed on exit, so `docker inspect` failing is itself
    the answer. Errors other than a clean "false" are treated as ALIVE: a docker
    hiccup must not be read as a dead pass and end a wait that is working.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "inspect", "-f", "{{.State.Running}}", container_name,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
    except Exception as e:
        logger.warning(f"Liveness check for {container_name} failed ({e}); assuming alive.")
        return True
    out = stdout.decode(errors="replace").strip().lower()
    if out == "true":
        return True
    if out == "false":
        return False
    # Not found: the container exited and --rm removed it.
    return proc.returncode == 0


def _read_design_review(messages: list, pass_key: str) -> str:
    """Return the saved design document for review in chat."""
    ui = _DESIGN_PASS_UI[pass_key]
    path = _design_review_path(messages, pass_key)
    if not path:
        return f"⚠️ **No project bound to this conversation.** Run `{ui['command']}` first."
    if not os.path.exists(path):
        # The one moment the archive is worth mentioning. Without this it is a
        # feature nobody discovers at exactly the point they need it, which is
        # indistinguishable from not having built it.
        archives = _archived_designs(messages, pass_key)
        recovery = ""
        if archives:
            when = time.strftime("%H:%M:%S on %d %b",
                                 time.localtime(os.path.getmtime(archives[0])))
            recovery = (f"\n\n📦 An earlier {ui['noun']} from **{when}** was archived "
                        f"when a later gate run displaced it. Bring it back with "
                        f"`!restore {pass_key}`.")
        return (
            f"📭 **No {ui['noun']} to review yet.**\n\n"
            f"Run `{ui['command']}` to generate one. If you just started it, give it a "
            f"few seconds and try `!review` again.{recovery}"
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
    except Exception as e:
        return f"❌ **Could not read the {ui['noun']} document:** {e}"

    if not content:
        return f"⚠️ **The {ui['noun']} document is empty.** Re-run `{ui['command']}`."

    # A report naming two failures gets one of them diagnosed and the rest listed
    # as DEFERRED (bugfix.md B13). Those bullets are the whole reason deferring is
    # safe rather than lossy, and they sit at the bottom of a long document where
    # they will not be read - so they are repeated as the next action.
    deferred = re.findall(r"^\s*[-*]\s*DEFERRED:\s*(.+?)\s*$", content, re.MULTILINE)
    deferred_note = ""
    if deferred:
        items = "\n".join(f"  - {d}" for d in deferred)
        deferred_note = (
            f"\n\n⏭️ **{len(deferred)} other symptom(s) in your report were not "
            f"diagnosed** — they are separate bugs, not part of this fix:\n{items}\n\n"
            f"Run `!bugfix <symptom>` for each once this one is done.\n"
        )

    if UNCITED_MARKER in content:
        approve_line = (
            f"- **`!approve` will refuse this.** The design relies on code that does "
            f"not say what it quotes. Fix the RELIES bullets and delete the UNVERIFIED "
            f"banner in `{path}` to override, or re-run `{ui['command']}`."
        )
    elif _is_unverified(content):
        # Say it before the document rather than after. The diagnosis below reads
        # exactly as confidently as a verified one; the only thing distinguishing
        # them is this banner, so it goes where it will be read first.
        approve_line = (
            f"- **`!approve` will refuse this.** Fix section 2 and delete the "
            f"UNVERIFIED banner in `{path}` to override, or re-run `{ui['command']}`."
        )
    else:
        approve_line = f"- **Accept and build:** `!approve`"

    return (
        f"{ui['title']} — {ui['subtitle']}\n\n"
        f"---\n\n{content}\n\n---\n"
        f"{deferred_note}\n"
        f"{approve_line}\n"
        f"- **Regenerate:** `{ui['command']}`\n"
        f"- **Edit by hand:** `{path}` — your edits are used as-is by `!approve`."
    )


async def _run_design_review(messages: list, pass_key: str, streaming: bool = False):
    """
    Run distillation pass 1 only, then yield the design for review.

    Launches detached and polls for the output rather than blocking on the
    container, so a slow cold-start cannot hang the chat turn indefinitely.

    Yields (is_final, text). Non-final items are progress for a streaming client
    and are dropped by a blocking one; exactly one final item is always yielded,
    and nothing follows it. An empty non-final text is a keepalive: it renders as
    nothing and exists only to reset the read timeouts between here and the
    browser.
    """
    ui = _DESIGN_PASS_UI[pass_key]

    # Clear every design document, not just this pass's. entrypoint.sh keeps
    # distill_*.md on a resume run precisely so `!approve` can reuse them, so a
    # sibling left from the other gate would sit on disk indefinitely and be one
    # mis-read marker away from being built.
    #
    # Archived rather than deleted - see _archive_design_document. Still removed
    # from where anything can build it; just no longer destroyed.
    archived = []
    for key in DESIGN_PASSES:
        dest = _archive_design_document(messages, key)
        if dest:
            archived.append((key, dest))

    _write_design_pass(messages, pass_key)

    result = await _trigger_build_pipeline_safe(
        messages,
        extra_env={
            "PIPELINE_MODE": "distill_only",
            "DISTILL_PASSES": pass_key,
            "DISTILL_DESIGN_PASS": pass_key,
        },
        mode_label=f"Review Gate ({ui['label']})",
        skip_cooldown=True,
    )

    # A non-container-name result means the trigger failed or was aborted.
    if not result.startswith("cline-builder-"):
        yield True, result
        return

    container_name = result
    path = _design_review_path(messages, pass_key)
    if not path:
        yield True, (f"⚠️ **{ui['label']} pass started** (`{container_name}`) but no "
                     f"project directory is bound to this conversation.")
        return

    # Streaming buys a far longer wait, because the router's 700s is a gap
    # between chunks rather than a total. A blocking caller has no heartbeat to
    # offer and stays under it.
    budget = (DESIGN_REVIEW_TIMEOUT_STREAMING.get(pass_key, DESIGN_REVIEW_TIMEOUT)
              if streaming else DESIGN_REVIEW_TIMEOUT)

    started = time.time()
    deadline = started + budget
    last_status = ""
    last_liveness = 0.0
    seen_running = False
    last_emit = started

    def _elapsed() -> str:
        secs = int(time.time() - started)
        return f"{secs // 60}:{secs % 60:02d}"

    if streaming:
        yield False, (f"🩺 **{ui['label']} pass running** (`{container_name}`)\n\n"
                      if pass_key == "bugfix" else
                      f"🏗️ **{ui['label']} pass running** (`{container_name}`)\n\n")
        # Only the OTHER pass is worth reporting. Re-running `!architect` over an
        # old architect document is the expected thing; quietly displacing a
        # verified diagnosis from the other gate is the surprise, and is exactly
        # what used to be unrecoverable.
        for key, _dest in archived:
            if key != pass_key:
                yield False, (
                    f"📦 Your existing **{_DESIGN_PASS_UI[key]['noun']}** was moved "
                    f"aside, not deleted — `!restore {key}` brings it back.\n\n"
                )

    while time.time() < deadline:
        await asyncio.sleep(DESIGN_REVIEW_POLL_SECS)

        if os.path.exists(path) and os.path.getsize(path) > 0:
            # Let the writer finish flushing before reading.
            await asyncio.sleep(1)
            yield True, _read_design_review(messages, pass_key)
            return

        # Report progress as it changes. Purely informational - see
        # _read_distill_status on why this must not gate the wait.
        if streaming:
            status = _read_distill_status(messages)
            if status and status != last_status:
                last_status = status
                last_emit = time.time()
                yield False, f"`{_elapsed()}` · {status}\n"
            elif time.time() - last_emit >= DESIGN_REVIEW_HEARTBEAT_SECS:
                # Empty content renders as nothing and resets every read timeout
                # between here and the browser. This is the whole reason a
                # 45-minute pass can report back in the turn that asked for it.
                last_emit = time.time()
                yield False, ""

        # Until the container has been seen running, check on every poll rather
        # than every DESIGN_REVIEW_LIVENESS_SECS, and read "not running" as "not
        # created yet" for the first SAFETY_MONITOR_STARTUP_SECS. `compose run -d`
        # is fire-and-forget, and with the ephemeral overrides compose does not
        # create the build container until its Postgres and Redis are healthy -
        # which is how a pass that went on to finish was reported as having
        # exited after 0:05.
        starting = not seen_running
        if starting or time.time() - last_liveness >= DESIGN_REVIEW_LIVENESS_SECS:
            last_liveness = time.time()
            alive = await _container_is_running(container_name)
            if alive:
                seen_running = True
            elif starting and time.time() - started < SAFETY_MONITOR_STARTUP_SECS:
                continue
            if not alive:
                # The document is re-checked because a container can exit
                # immediately after writing it; without this the race turns a
                # successful pass into a reported failure.
                await asyncio.sleep(DESIGN_REVIEW_DEATH_GRACE_SECS)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    yield True, _read_design_review(messages, pass_key)
                    return
                yield True, (
                    f"❌ **{ui['label']} pass stopped without producing a {ui['noun']}.**\n\n"
                    f"The container (`{container_name}`) exited after {_elapsed()}.\n"
                    f"Run `!logs` for the reason — a failed model load and an aborted "
                    f"pass both land here.\n"
                )
                return

    extra = ""
    if pass_key == "bugfix":
        extra = (" A bugfix pass re-runs itself once per failed reproduction, so "
                 "this is normal on a hard bug.")
    status = _read_distill_status(messages)
    where = f"\nIt was last seen at: *{status}*.\n" if status else ""
    yield True, (
        f"⏳ **{ui['label']} pass is still running** (`{container_name}`).\n\n"
        f"It exceeded the {budget}s wait.{extra}\n{where}"
        f"Type `!review` in a moment to see the result, or `!logs` to watch progress."
    )


def _stop_build_pipeline() -> str:
    """Stops and removes all cline-builder containers."""
    try:
        # Get list of containers
        list_cmd = ["docker", "ps", "-a", "--filter", "name=cline-builder", "--format", "{{.Names}}"]
        containers = subprocess.run(list_cmd, capture_output=True, text=True).stdout.strip().split("\n")
        
        if not containers or not containers[0]:
            return "📭 **No active build pipelines to stop.**"
        
        # Stop and remove them
        for name in containers:
            if name:
                logger.info(f"Stopping container: {name}")
                subprocess.run(["docker", "stop", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(["docker", "rm", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        return f"🛑 **Stopped and cleared {len(containers)} build pipeline(s).**"
    except Exception as e:
        return f"❌ **Stop Command Failed:** {e}"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False, log_level="warning")