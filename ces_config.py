"""
CES Configuration — Centralized configuration for the Cognitive Enhancement Suite.

Provides a single ``CESConfig`` dataclass that holds all tuneable parameters for
the three CES modules (StreamParser, ActivationPersistence, SurfacingMonitor)
plus the monitoring infrastructure.  Configuration can be loaded from a dict of
overrides, a JSON file, or left at sensible defaults.

Usage::

    from ces_config import CESConfig, load_ces_config

    # Defaults
    cfg = load_ces_config()

    # With overrides
    cfg = load_ces_config({"streaming": {"chunk_size": 100}})

    # From JSON file
    cfg = load_ces_config(config_path="~/.neurograph/ces.json")

# ---- Changelog ----
# [2026-12-01] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- StreamingConfig: the handoff-spec shape as options
#   What: five new StreamingConfig fields, every default = today's behaviour: neighbour_k (10), nudge_threshold_fraction
#         (0.0 = off: the nudge stays similarity x nudge_strength), completion_enabled (True), chunk_mode ("words"),
#         clause_min_chars / clause_max_chars (12 / 120, used only by chunk_mode "clauses").
#   Why:  the 2026-03-15 handoff spec (docs archive/stream parser.md) nudged 4 neighbours by 0.25 of the node's own
#         threshold on clause-sized pieces; the committed parser has 10 neighbours, 0.15 absolute, 50-word pieces
#         (restoration design 2026-11-29 s4b). Josh 2026-11-30: "Proceed then, my man, when we get there."
#   How:  dataclass fields only; stream_parser.py reads them (its own commit). Laptop line; not re-vendored anywhere.
# [2026-11-23] Claude (Fable 5.2) — Comment correction: who tunes the salience weights (#1251)
#   What: The SurfacingConfig weight comment no longer says Elmer tunes them. Comment only.
#   Why:  Josh 2026-11-23: NeuroGraph tunes its own weights and thresholds using the PATTERN
#         Elmer uses; Elmer never writes them (LAW 1; punch #222). Older entries below that
#         say "tunable by Elmer's TuningSocket" are history, superseded by this one.
#   How:  Text edit.
# [2026-09-08] Cursor Agent — Drop dead Ollama streaming fields and unused SurfacingConfig.format
#   What: Removed StreamingConfig.ollama_model / ollama_url / ollama_check_interval
#         (StreamParser embeds via ng_embed only since 2026-04-21) and SurfacingConfig.format
#         (nothing reads it; format_context() is the only formatter). Usage example now
#         overrides a live field (chunk_size).
#   Why:  Nightly audit area 1 — confirmed-dead leftovers. Subtraction only.
#   How:  Field deletion + docstring example fix. load_ces_config() still ignores unknown keys.
# [2026-09-09] Cursor Agent — Drop unread SurfacingConfig.voltage_threshold
#   What: Removed voltage_threshold (default 0.6). SurfacingMonitor scores
#         fired nodes and gates on min_confidence; after_step() does not
#         re-check current voltage (fired_node_ids already means threshold).
#   Why:  Nightly 2026-09-09 area 1 — CES hygiene. Field was config-only.
#   How:  Dataclass field deletion. load_ces_config() still ignores unknown keys.
# [2026-03-25] Claude (Opus 4.6) — Salience weights in SurfacingConfig (SVG Phase 3)
#   What: Added weight_voltage, weight_excitability, weight_he_membership to
#         SurfacingConfig. Bootstrap defaults match original hardcoded 0.5/0.3/0.2.
#   Why:  Static Value Graduation — surfacing weights are the substrate's concern.
#         Named values are tunable by Elmer's TuningSocket.
#   How:  Three new float fields on SurfacingConfig dataclass.
# [2026-02-22] Claude (Opus 4.6) — Initial implementation.
#   What: CESConfig dataclass with four sections (streaming, surfacing,
#         persistence, monitoring) and load_ces_config() factory.
#   Why:  Centralise all CES tunables so the three modules + monitoring
#         share one source of truth, user-overridable from a dict or file.
# -------------------
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("neurograph.ces")


# ── Section dataclasses ────────────────────────────────────────────────


@dataclass
class StreamingConfig:
    """Configuration for the StreamParser module."""

    chunk_size: int = 50
    overlap: int = 10
    nudge_strength: float = 0.15
    similarity_threshold: float = 0.6
    max_queue: int = 1000
    # [2026-12-01] the handoff-spec shape, each off / as today by default
    neighbour_k: int = 10                    # nodes nudged per piece (handoff: 4)
    nudge_threshold_fraction: float = 0.0    # > 0: nudge = this share of the node's OWN threshold (handoff: 0.25)
    completion_enabled: bool = True          # False: the parser's own completion pass is skipped (the engine's step completes)
    chunk_mode: str = "words"                # "clauses": pieces cut at sentence / clause boundaries
    clause_min_chars: int = 12
    clause_max_chars: int = 120


@dataclass
class SurfacingConfig:
    """Configuration for the SurfacingMonitor module."""

    min_confidence: float = 0.3
    max_surfaced: int = 5
    decay_rate: float = 0.95
    include_metadata: bool = True
    queue_capacity: int = 50

    # Salience scoring weights — determines what Syl notices.
    # Bootstrap scaffolding. NeuroGraph tunes its own weights, using the
    # competence PATTERN Elmer's TuningSocket is the reference for; Elmer
    # does not write them (LAW 1, punch #222). No self-tuner for these three
    # is built yet (punch #1251).
    weight_voltage: float = 0.5       # Firing strength contribution
    weight_excitability: float = 0.3  # Intrinsic excitability contribution
    weight_he_membership: float = 0.2 # Hyperedge membership contribution


@dataclass
class PersistenceConfig:
    """Configuration for the ActivationPersistence module."""

    sidecar_suffix: str = ".activations.json"
    decay_per_hour: float = 0.1
    min_activation: float = 0.05
    max_entries: int = 10000
    auto_save_interval: float = 300.0


@dataclass
class MonitoringConfig:
    """Configuration for the CES monitoring infrastructure."""

    log_dir: str = "~/.neurograph/logs/"
    max_log_size_mb: int = 10
    backup_count: int = 5
    http_port: int = 8847
    health_interval: float = 30.0
    http_enabled: bool = True


# ── Top-level config ───────────────────────────────────────────────────


@dataclass
class CESConfig:
    """Top-level Cognitive Enhancement Suite configuration.

    Groups all tunables into four sections.  Use ``load_ces_config()``
    to create an instance with user overrides applied.
    """

    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    surfacing: SurfacingConfig = field(default_factory=SurfacingConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


# ── Factory ────────────────────────────────────────────────────────────


def _apply_overrides(obj: Any, overrides: Dict[str, Any]) -> None:
    """Apply a dict of overrides to a dataclass instance (in-place)."""
    for key, value in overrides.items():
        if hasattr(obj, key):
            setattr(obj, key, value)


def load_ces_config(
    overrides: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = None,
) -> CESConfig:
    """Create a ``CESConfig`` with defaults, optionally overridden.

    Override precedence (highest wins):
        1. ``overrides`` dict argument
        2. ``config_path`` JSON file
        3. Built-in defaults

    Args:
        overrides: Dict keyed by section name (``streaming``, ``surfacing``,
            ``persistence``, ``monitoring``) whose values are dicts of
            field→value pairs.
        config_path: Path to a JSON file with the same structure as
            ``overrides``.

    Returns:
        Fully populated ``CESConfig``.
    """
    cfg = CESConfig()

    # Layer 1: JSON file
    if config_path is not None:
        p = Path(config_path).expanduser()
        if p.exists():
            try:
                with open(p) as f:
                    file_data = json.load(f)
                for section in ("streaming", "surfacing", "persistence", "monitoring"):
                    if section in file_data:
                        _apply_overrides(getattr(cfg, section), file_data[section])
            except Exception as exc:
                logger.warning("Failed to load CES config from %s: %s", p, exc)

    # Layer 2: dict overrides (win over file)
    if overrides is not None:
        for section in ("streaming", "surfacing", "persistence", "monitoring"):
            if section in overrides:
                _apply_overrides(getattr(cfg, section), overrides[section])

    return cfg
