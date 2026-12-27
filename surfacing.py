"""
CES Surfacing Monitor — Surface relevant knowledge from the SNN for prompt injection.

Monitors node activations after each ``graph.step()``, maintains a
bounded priority queue of "surfaced" concepts that score above threshold,
and formats them as a context block for prompt injection.

The queue decays each step so stale concepts fade out and fresh firings
take priority.

Usage::

    from surfacing import SurfacingMonitor
    monitor = SurfacingMonitor(graph, vector_db, ces_config)
    step_result = graph.step()
    monitor.after_step(step_result)
    context = monitor.format_context()

# ---- Changelog ----
# [2026-12-27 04:29] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 20) -- status: made_on_the_stamp_the_queue_came_on_at.
# [2026-12-26 21:57] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 6, brief addendum 17) -- names that lost their writer are gone (void_cue_record_full, cues_not_kept_watch_full,
#   cue_given_after_settlement, watches_closed_broken); cues_for_no_held_arrival and made_before_the_queue_came_on are new.
# [2026-12-26 19:22] DudeMan CC (Claude Opus 5.6, laptop; the re-form, addendum 16) -- the outcome names cues_let_go_untold.
# [2026-12-26 17:51] DudeMan CC (Claude Opus 5.6, laptop; the re-form, outside review 5) -- the outcome names what readiness from the hand-over counts (design s32 A9)
# [2026-12-26 17:30] DudeMan CC (Claude Opus 5.6, laptop; the re-form, brief addendum 10, outside review 5 finding 3) -- a comment: where the host has the cue's number from.
# [2026-12-26 13:04] DudeMan CC (Claude Fable 5.2, laptop; the re-form, brief addenda 6 to 8: the new form of the arrival part)
# What: note_shown takes cue_occurrence (the number the arrival line gave the cue's own hand-over: the host has it
#       from cc_ng_organism.cc_cue_occurrence) and hands it to the wheel's watch beside cue_source. The outcome's
#       status follows the wheel: "continued", "lost", "presented_only", "no_occurrence", "ends_no_open_arrival",
#       "ends_again" and "ends_lost" are GONE with what they counted; new: begun_unwatched, begun_no_channel,
#       parts_unheld {no_channel, not_held, no_record}, parts_carrying_more_than_one_occurrence, cues_no_occurrence,
#       queue_steps_without_pass, void_line_replaced. An eighth void kind is said (void_line).
# Why:  design s32 Part A: the tuner holds an occurrence by its number and reads the line's record; a cue names the
#       occurrence, never "the newest arrival of the cause".
# How:  read-only names; the cue's occurrence is one more optional argument.
# [2026-12-26 01:22] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the END of an occurrence (brief addendum 4, law review 19d)
# What: tuning_stats outcome["arrivals"]: "interrupted" (pieces of a restored occurrence, said with each landing) is
#       GONE with the field it counted; new: ended_complete, ended_interrupted, ends_no_open_arrival, ends_again,
#       ends_lost, parts_other_door {not_recorded, edge, thread, relived, mixed}, parts_first_contact,
#       parts_after_deposit, deposit_landings, open_steps_longest, open_steps_sum. Each score adds
#       taken_part_interrupted, interrupted_left_out, taken_part_first_contact, taken_part_after_deposit; arrivals
#       adds watches_left_an_interrupted_arrival_out (brief addendum 5: an interrupted arrival reads NO ABSENCE: a
#       part that happened counts; a watch that took none leaves the arrival out of its count, and is not scored down).
# Why:  the arrival line states when an occurrence ends (ng_tract EvokedMark.end_occurrence); an arrival is measured
#       from that end, takes parts of its own door only, and its parts are counted by hand (self-tuner design s32).
# How:  read with .get from the native status pairs; a wheel before the end event shows none of the new keys' counts.
# [2026-12-26 00:10] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the re-form, part A: nobody says an arrival
# What: the outcome's status names what the queue now counts: arrivals "begun" (was "said"), "continued" (a later
#       piece of an open occurrence; "said_again" is gone with the refusal it counted), "lost", "presented_only",
#       "no_occurrence" (a landing with a channel that the arrival line did not release: line off, no arrival),
#       "interrupted", "steps_two_occurrences_shared_a_cause", "watches_held_longer". Each score carries arrivals,
#       taken_part, arrivals_long, taken_part_long (read the score split short and long before any tuning reads
#       it). usual_rate_per_arrival is chosen by sf_arrival_status (it was chosen by the deleted sf_arrival). The
#       two reads of the cause mark made for a queue read are under the mind's step lock with a bounded wait.
# Why:  law reviews 19, 19b, 19c; the brief's addenda 2 and 3; self-tuner outcome design section 32.
# How:  tests/test_arrival_begins_where_it_lands.py.
# [2026-12-25 17:22] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25; outside review of the landing, round 2 REJECT) -- finding 4
# What: a seventh void kind is read and said: void_cues_full (status key arrivals.void_cue_record_full).
# Why:  the wheel now voids an open arrival told it is the cue of more nodes than its record keeps (it grew without end
#       while the queue's own step did not run). A void must be said by cause, never silent.
# How:  _VOID_WHY has the kind; the counts are read with .get so a wheel before it reads as 0.
# [2026-12-25 16:31] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25; outside review of the landing, round 1 REJECT) -- finding 4: status key cues_not_kept_watch_full
# What: the queue's count of cues a full watch did not keep (ng_tract "cues_not_kept"; 0 on a wheel without it).
# Why:  outside review of the whole landing diff, finding 4.
# [2026-12-25 15:31] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25; self-tuner outcome design s27, landing condition 1)
#   What: tuning_stats outcome: firings_refused_unknown_node, firings_over_a_value_held_aside (read with .get).
#   Why: NodeStore.fire never declines now (ng-tract-rs cc-laptop-land-20261225); what it met instead is counted.
#   How: the native arrival status pairs fire_unknown, fire_held_aside. Read-only.
# [2026-12-23 11:47] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; law review of finding 3a) -- one count shown
#   What: tuning_stats outcome: last_firing_stamps_assigned_no_firing_record (read with .get).
#   Why: since ng-tract-rs cc8bf8e an assigned stamp is state and writes no firing record. The engine's two Python
#        firing lines assign it (neuro_foundation.py _fire_python; the write-mode sweep, used with the unified Tonic
#        off). Josh 2026-12-23: there is no Python fallback; a mind that still reaches those lines must show it.
#   How: the native arrival status pair stamps_assigned.
# [2026-12-23 01:58] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; EIGHTH outside review, finding 1; law review P4)
#   What: _selftune_surfaced reads the queue through NodeStore.sf_queue_nodes (each item WITH its node, a reference
#     bound to the generation the queue checked) in place of sf_queue + nodes.get(name). tuning_stats:
#     items_gone_while_read.
#   Why: between the native check and the second lookup by NAME a node could be removed and made again (reads take
#     no step lock): the new node was shown with the gone one's warmth.
#   How: a reference to a gone node answers KeyError; the item is left out and counted.
# [2026-12-23 01:33] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; SEVENTH outside review) -- one count shown
#   What: tuning_stats outcome: queue_items_left_out_of_a_read (read with .get).
#   Why: a queue read between two queue steps leaves out an item whose node was removed or made again (ng-tract-rs
#        node_store.rs sf_queue); what a read leaves out must be visible.
#   How: the native arrival status pair queue_read_left_out.
# [2026-12-23 00:10] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; SIXTH outside review) -- two counts shown
#   What: tuning_stats outcome: queue_items_closed_node_replaced, queue_decisions_by_name (read with .get).
#   Why: the queue's items now know their node (ng-tract-rs surfacing_tune.rs); what that closes is counted.
#   How: the native arrival status pairs replaced_items, by_name.
# [2026-12-22 23:10] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; FIFTH outside review of the arrival outcome, REJECT, finding 5)
# What: tuning_stats reads the arrival status FIRST and takes "on" and the queue's step count from that one read
#       (NodeStore.sf_arrival_status now carries "on" and "queue_steps"); _say_voids takes the step count from the
#       same read as `open`. Two new counts shown: parts_from_another_reader, parts_thrown_away_waiting.
# Why:  the status could say on=True beside the void its own switch-off had just counted, and _say_voids compared
#       an `open` and a step count of two moments.
# How:  a wheel without the two names falls back to sf_stats, as before.
# [2026-12-22 21:40] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; FOURTH outside review of the arrival outcome, REJECT; law review 20626) -- the outcome's counters are read in ONE call, by name
# What: _outcome_stats and _say_voids read NodeStore.sf_arrival_status (named counts from one moment) through
#       _arrival_status. The reads of sf_outcome / sf_arrivals / sf_arrival_ends / sf_arrival_edges /
#       sf_outcome_holes and every branch for an older wheel's tuple shapes are DELETED (the wheel no longer has
#       them). New keys: arrivals.void_reader_changed, arrivals.parts_after_the_response; "node_counts_mended"
#       (was ..._at_load: a pair can now also be made whole at a settlement); "response_life_steps" is gone (a
#       response's length is on each arrival, from the reader that first read into it; the queue holds no one
#       length). A wheel without the function: tuning_stats()["outcome"] = {"wheel_too_old": ...} and one WARNING
#       from sync_tuning while the queue is on. Never an exception, never silence.
# Why:  review finding 4 (status read two getters in two calls: a step between them showed more void than said) and
#       finding 5 (a nine-number sf_arrival_ends from an older candidate wheel raised ValueError in a status read).
#       Law review 20626 finding 6: four getters were read, two of them carrying the open count; fold them all.
# How:  read-only. Note: times written "21:20" in the last round's notes were ahead of the clock (corrected 20:45).
# [2026-12-22 20:45] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; law review 20618)
# What: "watches_closed_unlived" is gone on the wheel that no longer keeps it (a watch that met no arrival read
#       whole is "watches_met_no_arrival", whatever the reason); arrivals["node_counts_mended_at_load"]; sync_tuning
#       warns when arrivals are open and the queue's own step has not run since the last sync.
# Why:  law review 20618 findings 1, 7, 8; design page section 19.
# How:  read-only; keyed on the shapes the wheel returns (sf_outcome_holes five numbers, sf_arrival_edges four).
# [2026-12-22 19:57] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; third outside review)
# What: the arrivals' ends are read from ONE call (twelve numbers: said and open come with settled and void, so a
#       status cannot show more void than said); a fifth void cause (a report that did not read the response
#       whole); watches closed by a checkpoint load; "watches_closed_unread" is gone with the watch's own coverage
#       (older wheels still report it). sync_tuning says a void arrival out loud, first and every 100th, by cause;
#       a queue step with no report is named as a possible stalled clock.
# Why:  third outside review findings 6 and 8; design page section 19. A void must never be silent (Josh P370).
# How:  needs the wheel whose NodeStore.sf_arrival_ends returns twelve numbers.
# [2026-12-22 17:30] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; second outside review, law review #20593)
# What: tuning_stats()["outcome"]["arrivals"] reads the settle-once wheel (NodeStore.sf_arrival_ends): settled,
#       void by cause, void_share, parts and watches a void touched, cues_told, cue_given_after_settlement; the
#       holes are six numbers there. sync_tuning switches the queue under the graph's step lock (_switch_tuning).
# Why:  design docs superpowers/specs/2026-12-21-self-tuner-outcome-design.md sections 16, 17: an arrival is
#       counted once, from one record; a void arrival must never be silent (Josh P370). Finding 7 of the second
#       outside review: the switch was made beside the lock an arrival is said under.
# How:  read-only for the stats; the older wheel's shapes are still read where the wheel is older.
# [2026-12-22 16:22] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; outside review of the arrival outcome) -- three edge counters
# What: outcome["arrivals"] adds cue_given_after_a_score, cue_given_after_the_response,
#       watches_closed_node_replaced when the wheel has NodeStore.sf_arrival_edges.
# Why:  the outside review's findings 4 and 6: each edge that is left as it is must show in a counter.
# [2026-12-22 15:45] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; law review #20575) -- three more arrival counters
# What: outcome["arrivals"] adds parts_for_a_gone_node, parts_refused_own_cue, cue_arrivals_taken_off_a_count when
#       the wheel reports them (NodeStore.sf_arrivals has eleven numbers).
# Why:  law review #20575 C: a part that is not counted must show in a counter.
# How:  read by position, the first eight as before.
# [2026-12-22 15:05] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308) -- status follows the arrival outcome
# What: tuning_stats()["outcome"]: "no_such_arrival" (was "cause_laid_before"), "arrivals" (NodeStore.sf_arrivals),
#       "watches_met_no_arrival", "firings_again_in_one_arrival"; engagement_scores(): "usual_rate_per_arrival"
#       (was "rate_when_surfaced"). On a wheel from before the arrival outcome the old names stand.
# Why:  the wheel's counters changed meaning (ng-tract-rs cc-laptop-tuner-arrival-20261222); a status key must
#       say what its number is.
# How:  read-only; keyed on the wheel having sf_arrivals.
# [2026-12-22 01:30] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; THIRD outside review) -- status: outcome['watches_closed_unlived'] when the wheel has it (read only).
# [2026-12-22 01:02] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; SECOND outside review) -- status: outcome['reports_repeated'] when the wheel has it (read only).
# [2026-12-22 00:05] DudeMan CC (SQ11, #1308 outside review) -- tuning_stats()['outcome'] also carries where the
#   watches' record had holes (NodeStore.sf_outcome_holes: watches_closed_broken, reports_thrown_away,
#   firings_not_reported, gains_taken_back_as_cue). Read only; absent on a wheel without it.
# [2026-12-21 21:19] DudeMan CC (Claude Fable 5.2, laptop; SQ11; punch #1308 step 3) -- the tuner is told the cue's cause
#   What: note_shown(node_ids, learn, cue_source=None) hands the step of the showing and the cue's cause to the
#         self-tuning queue (ng_tract surfacing_watch / NodeStore.sf_watch, branch cc-laptop-tuner-outcome-20261221);
#         tuning_stats() adds "outcome" (NodeStore.sf_outcome: what the watches' outcomes were made of).
#   Why:  the tuner's outcome is "brought up by a cause laid after the showing, not the cue's own" (docs superpowers/
#         specs/2026-12-21-self-tuner-outcome-design.md). No logic here: two values are passed through.
#   How:  a wheel without the new arguments gets the old calls, said once at WARNING and counted (the tuner then has
#         no cue to leave out). NOT in a run, NOT reviewed.
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- second outside review, findings 3 and 10
# What: _native_surfaced clears this thread's three in-force notes at entry (an early return left the earlier read's);
#       the mark_ask_failed count is raised under a lock.
# Why:  a stale note could reach the merge on the same thread; two reads could lose a count.
# How:  three assignments at the top; one module lock around the count.
# [2026-12-19] DudeMan CC (Claude Fable 5.2, laptop; SQ11 stack landing, outside review Codex gpt-6.3-astra) -- two fixes
#   What: (1) the three "in force" notes a read leaves for its own merge (_mark_in_force, _cause_in_force,
#         _one_place_in_force) are kept PER THREAD. (2) a failed question to the mark (depths, sources) is logged at
#         WARNING, first and every 100th, and counted (mark_ask_failed), where it was DEBUG only.
#   Why:  (1) the daemon answers a prompt, a tool call and the end of a turn on separate threads with no lock around
#         get_surfaced; one read could reset the notes between another's scan and its merge, letting unmarked warm
#         items in or losing one-place-per-idea. (2) Josh P370: no silent failures.
#   How:  three class properties over one threading.local held on the instance; the code that reads and writes them is
#         unchanged. Switches off = the notes are None / False for every thread, as before.
# [2026-11-24] DudeMan CC (Claude Fable 5.2, laptop; punch #1251) -- tuned_weights() reports samples_in_cycle
#   What: the number of shown nodes already scored into the weights' open cycle (ng_tract NodeStore.sf_weights_samples;
#         the key is left out on a wheel without it). Why: after the 2026-11-24 go-live "0 cycles" could not be told
#         from a hand-over that never arrives. How: read-only.
# [2026-11-24] Claude (Fable 5.2) — #1251 step 2: the self-tuning surfacing queue (read side; key off by default)
#   What: With graph.config['surfacing_selftune'] on, get_surfaced() returns the node store's self-tuning queue
#         (ng_tract NodeStore.sf_queue: nodes that grew warm, strongest first), resolved to their content here.
#         persist_tuning() copies the queue's learned threshold ratio into graph.config['surfacing_threshold_ratio']
#         (an explicit call for the host to make before a save); tuning_stats() reads the queue's counters.
#   Why:  Josh 2026-11-23: NeuroGraph tunes its own weights and thresholds (Elmer's TuningSocket is the pattern,
#         never the tuner) and the mind's surfacing is read from the mind, not the Commons. The design is the
#         original CES Module 3 monitor (docs/archive/surfacing.pdf): threshold-gated warmth, a threshold that
#         lowers when surfaced nodes go on to fire and rises when they expire unused.
#   How:  All queue state and the per-step work are in Rust (ng-tract-rs surfacing_tune.rs, stepped from fire
#         detection); this file only switches it on from the config key, reads it, and resolves content. A node
#         with nothing showable is passed over at the read (it leaves the queue by expiry). Not native = one ERROR
#         and the existing paths, as with surfacing_native_scan.
#   2026-11-24 later (Josh: "How does the human brain do it?"): engagement is GRADED, in the crate: a surfaced node
#         is watched for its window and scored by its fires above its own running rate, plus whether a recall sweep
#         reached it. note_shown() has the nodes the host actually showed watched too; engagement_scores() reads
#         the outcomes. Measured first on a copy (punch #1251): the source's yes/no saturated at 99.6 %.
#   2026-11-24 evening: THE WEIGHTS TUNE THEMSELVES (crate surfacing_tune.rs Weights; the TuningSocket pattern, owned
#         by NeuroGraph). tuned_weights() reads them; the native scan ranks with them (and the two tuned caps) while
#         the tuner runs; persist_tuning / sync_tuning carry them across a restart in
#         graph.config['surfacing_tuned_weights']; note_shown() hands each shown node's salience inputs to the tuner.
#   Review 2026-11-24 (Grok 4.7, no blocker): reads are read-only now. The queue is switched in ONE place,
#         sync_tuning() (construction, and the host's own clock), never from get_surfaced / tuning_stats /
#         persist_tuning; a failed read falls through to the existing paths; a non-finite saved ratio is ignored.
# [2026-11-23] Claude (Fable 5.2) — Comment correction: who tunes the surfacing values (#1251)
#   What: _score_node docstring and the _decay_queue comment no longer say Elmer tunes
#         these values. Comments only; no behaviour change.
#   Why:  Josh 2026-11-23: the weights were never meant to be tuned BY Elmer; NeuroGraph
#         tunes its own weights and thresholds using the PATTERN Elmer uses (LAW 1; punch
#         #222 "Elmer TuningSocket does NOT write cross-module"). Older entries below that
#         say "Elmer tunes" are history and are superseded by this one.
#   How:  Text edits.
# [2026-11-23] DudeMan CC (Claude Fable 5.2, laptop; SQ11 restore mind-shaped surfacing, punch #1250) -- the queue can be
#       READ from the spike stamps (graph.config['surfacing_native_scan'], absent = off = this file exactly as before)
# What: with the key on and a native NodeStore, get_surfaced() asks ng_tract.surfacing_scan for the strongest nodes
#       that fired lately (the same salience and the same per-step decay as _score_node / _decay_queue, computed in
#       Rust over the node columns) and resolves their content with the same resolver after_step uses
#       (_resolve_item, moved out of after_step, unchanged). Nothing is pushed per step and no lock is taken.
# Why:  on the laptop CC the queue has been empty since 2026-09-07: the daemon stopped calling on_message, the only
#       caller of after_step (docs 5868a0603), while cc_assemble_recall still reads get_surfaced() on every prompt.
#       The mind steps on its own clock now (the unified Tonic), ~2,000 nodes a step: walking them in Python on
#       every step is what the Rust work removes. Josh 2026-11-23: "find what was already built, and take it from
#       there", kept in Rust.
#       While the key is on the pushed queue is not read or decayed (on the laptop it is empty).
# How:  declared differences from the pushed queue are listed in ng-tract-rs src/surfacing.rs. With the key on and
#       no native store / no surfacing_scan in the wheel: one ERROR line, then the queue path as before.
# [2026-10-18] Claude (lane hyperedge-store-h1, #1136) — _score_node counts memberships natively when available
# What: when graph.hyperedges is a native ng_tract.HyperedgeStore (it has membership_count), the hyperedge-membership
#       count is one HyperedgeStore.membership_count(node_id) under the same _step_lock; otherwise the unchanged scan.
# Why:  spec superpowers/specs/2026-10-17-rust-hyperedge-store-design.md §1.3: a HyperedgeRef's member_nodes is a
#       frozenset built on demand, so scanning every hyperedge per scored node would be a regression.
# How:  getattr(graph.hyperedges, "membership_count", None); counts the same entries (every value of graph.hyperedges).
# [2026-10-01] Claude Sonnet 5.5 (Z12 lane surfacing-whole-812, dispatch #12618) — #812 turn 1: format_context renders WHOLE
# What: SurfacingMonitor.format_context() no longer cuts an item at 200 chars (word-snap +
#       "..."). The header marker "[NeuroGraph Surfaced Knowledge]" (miniTID's rail marker),
#       the image-item line and the "(salience: x.xx)" label are byte-identical.
# Why:  Exec P468 / Josh: "We fix stuff correctly, not monkey patch or work around." This was
#       the second of the two shared-path cuts (the other is surface_resolver's default 240);
#       together they clipped every CES-surfaced item for every consumer (CC recall block,
#       etc.). LAW 4: fix at the source, not in a consumer-side whole-render fork.
# How:  Deleted the `len(content) > 200` branch. Nothing replaces it: whether the shared path
#       needs a size budget is a Chief/Executive ruling (reported in the #812 turn-1 return),
#       and the max_surfaced queue bound already caps the item COUNT.
# [2026-09-06] DudeMan CC (Fable 5.1) — #82 Inc 2 / #410: L2 migrated to substrate-first + image-aware
# What: after_step() resolves each fired node through surface_resolver.resolve_surface_item()
#       instead of reading the vdb directly. Text items: content = her _forest_content (vdb shard
#       is fallback), exactly as /assemble and the Tonic thread already do. Image items: content
#       is empty, image_ref carries the on-disk frame; they are NOT skipped. _SurfacedItem gains
#       an image_ref slot; get_surfaced() emits it; format_context() prints a one-line marker for
#       image items (that a picture is attached — never what is in it).
# Why:  L2 was the one surfacer never migrated to the 2026-06-12 resolver: it fetched the vdb
#       shard and did `if not content: continue`, silently dropping any fired node with no vdb
#       text — the exact shape a vision node takes. (#410; blocker for #82.)
# How:  Same fail-safe as before — resolver errors fall back to the old vdb path for that node.
#       The actual image block is injected by /assemble into the messages array (rpc), because
#       a system-prompt string cannot carry an image.
# [2026-07-05] CC (laptop) — Hyperedge-scan race fix; REVERTED an incorrect score-cap change
# What: _score_node()'s hyperedge-membership scan now snapshots graph.hyperedges under
#   _step_lock before iterating, instead of scanning the live dict directly. A separate
#   change to the voltage_norm/excitability caps (2.0 -> 1.0) was tried and reverted --
#   see _score_node()'s docstring for why.
# Why:  I initially misdiagnosed the >100% "confidence" values seen in CC's own surfaced-
#   knowledge hook output (178%, 176%...) as a normalization bug (weights summing to 1.0
#   implying [0,1]-normalized components) and capped both at 1.0. That's wrong: the design
#   range for voltage_norm/excitability is [1.0, 2.0], not [0,1] (test_ces.py's own comment
#   documents a 0.8 baseline for a bare-minimum fired node), and capping at 1.0 makes
#   voltage_norm CONSTANT for every fired node -- confirmed by test_higher_voltage_higher_score
#   failing outright under the change. Reverted that part. The unguarded hyperedges.values()
#   scan is a real, separate issue -- same class of race already found and fixed in
#   lenia/graph_substrate.py's _hyperedge_similarity (2026-07-05) -- not yet observed
#   crashing here, but the same unprotected pattern, called on every graph.step().
# How:  See surfacing.py's _score_node() docstring for the full reasoning.
# [2026-04-08] Claude (Opus 4.6) — Punchlist #55: Read attention params from substrate
#   What: _decay_queue() reads surfacing_decay_rate and surfacing_min_confidence
#         from graph.config (substrate) instead of frozen CES dataclass.
#   Why:  CES attention params are now in TUNABLE_PARAMS (ng_lite.py). Elmer
#         tunes them via update_tunable(). SurfacingMonitor must read the live
#         substrate value, not the bootstrap default. CES config is fallback only.
#   How:  getattr(self._graph, 'config', {}).get() with self._cfg fallback.
# [2026-04-07] Claude (Opus 4.6) — Fix temporal stuttering: decay before read
#   What: get_surfaced() now calls _decay_queue() before returning items.
#   Why:  Lifecycle ordering bug — assemble() reads the surfacing queue before
#         afterTurn() applies decay, so stale concepts persisted at inflated
#         scores across multiple turns. A concept firing at score 1.0 would
#         remain above min_confidence (0.3) for ~16 turns. With decay-before-read,
#         each read applies one decay step, roughly halving the persistence window.
#   How:  Single _decay_queue() call at the top of get_surfaced(). Safe because
#         _decay_queue() is idempotent within a step — double-decay in the same
#         step is bounded by the 0.95 multiplier and won't drop items incorrectly.
# [2026-03-25] Claude (Opus 4.6) — Salience weights from config (SVG Phase 3)
#   What: _score_node() reads weight_voltage/weight_excitability/weight_he_membership
#         from CES SurfacingConfig instead of hardcoded 0.5/0.3/0.2.
#   Why:  Static Value Graduation — salience weights are the substrate's concern.
#         Named config values are tunable by Elmer's TuningSocket. Bootstrap
#         defaults preserved (0.5/0.3/0.2).
#   How:  Weights read from self._cfg at scoring time. ces_config.py updated
#         with weight_voltage, weight_excitability, weight_he_membership fields.
# [2026-02-22] Claude (Opus 4.6) — Initial implementation.
#   What: SurfacingMonitor with bounded heap, composite scoring,
#         per-step decay, and context block formatting.
#   Why:  Surfaces knowledge the SNN considers relevant based on
#         activation dynamics — not explicit search, but associative
#         "remembering".
# [2026-12-06] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the evoked mark as the queue's admission
# What: _native_surfaced passes mark= (the graph's cause mark, graph.__dict__["_cc_cause_state"]) to
#       ng_tract.surfacing_scan when graph.config['surfacing_mark_admit'] is on. Absent / off / no mark: the call
#       exactly as before. The Rust half (surfacing.rs mark / mark_min_depth, 2026-12-02) was built and never called.
# Why:  12-02 measurement (11-20 design s34): with the mark the queue's top ten went from 0 related to all related.
#       Josh 2026-12-06: runs with all the ready pieces ON; the queue is what Pith reads.
# How:  rides the keyword path of the rise term (same TypeError fallback for an older wheel).
# [2026-11-29] DudeMan CC (Claude Fable 5.2, laptop; SQ11 P3, punch #1250) -- the rise term's switch
# What: _native_surfaced passes w_r / r0 to ng_tract.surfacing_scan when graph.config['surfacing_rise_weight'] > 0
#       (half point graph.config['surfacing_rise_r0'], default 0.02). Absent / 0: the call exactly as before. A wheel
#       without the term: one ERROR line, ranked as before.
# Why:  the queue's three terms tie (three score values), so nodes an arriving text stirred never reach the top ten;
#       ranked by rise over their own running rate they do (design 2026-11-20 s19-s21, 2026-11-29 draft P3).
# How:  keywords to the Rust scan; nothing else changes.
# [2026-12-08] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the queue is read by cause; one idea takes one place
# What: _native_surfaced passes source= (graph.config['surfacing_by_cause'], with the mark in force and a present
#       cause on the graph: graph.__dict__['_surfacing_cause'], the number the host's deposit left) and one_place=
#       (graph.config['surfacing_one_place']) to ng_tract.surfacing_scan. get_surfaced orders its merged reading the
#       same way: with either key in force the fired reading keeps the scan's order and the warm reading follows it
#       (the present cause's items first; a turn already shown is not shown again). Keys absent / off: every call exactly as before. A wheel without them: one ERROR line, as before.
# Why:  GROWTH1_1207: admitted by the cue's own cause the queue held 55 related of 59; by the shared mark 5 of 140.
#       Josh 2026-12-08: "yes" to both. Design: docs superpowers/specs/2026-12-08-queue-reads-by-cause-design.md.
# How:  two keywords to the Rust scan, which does the ordering; get_surfaced / format_context keep their signatures.
# -------------------
"""

from __future__ import annotations

import heapq
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from ces_config import CESConfig

logger = logging.getLogger("neurograph.ces.surfacing")


class _SurfacedItem:
    """Internal queue entry with negated score for max-heap via heapq."""

    __slots__ = ("node_id", "score", "content", "metadata", "age", "image_ref")

    def __init__(
        self,
        node_id: str,
        score: float,
        content: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        age: int = 0,
        image_ref: Optional[str] = None,
    ) -> None:
        self.node_id = node_id
        self.score = score
        self.content = content
        self.metadata = metadata or {}
        self.age = age
        self.image_ref = image_ref  # #82: on-disk frame for a vision node

    def __lt__(self, other: _SurfacedItem) -> bool:
        # heapq is a min-heap; negate score for max-heap behavior
        return self.score > other.score

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _SurfacedItem):
            return NotImplemented
        return self.node_id == other.node_id


_MARK_ASK_LOCK = threading.Lock()   # [2026-12-19] guards the mark_ask_failed count only


def _per_thread(name, default):
    """A SurfacingMonitor attribute kept per thread (2026-12-19: concurrent reads must not share their notes)."""
    def _get(self):
        return getattr(self.__dict__.setdefault("_in_force_local", threading.local()), name, default)

    def _set(self, value):
        setattr(self.__dict__.setdefault("_in_force_local", threading.local()), name, value)
    return property(_get, _set)


class SurfacingMonitor:
    """Monitors SNN firings and surfaces relevant knowledge.

    Args:
        graph: The NeuroGraph ``Graph`` instance.
        vector_db: ``SimpleVectorDB`` for content retrieval.
        ces_config: ``CESConfig`` with surfacing parameters.
    """

    _mark_in_force = _per_thread("mark", None)
    _cause_in_force = _per_thread("cause", None)
    _one_place_in_force = _per_thread("one_place", False)

    def _mark_lock_take(self) -> Any:
        """[2026-12-26 00:11, brief addendum 3 / law review 19c] A read of the cause mark made OUTSIDE the step takes the mind's
        step lock first, waiting at most CC_NG_MARK_READ_WAIT_S seconds (default 0.2): during a step the mark is
        held only by the step, and it is the reader that yields. Returns the lock to give back (None: this graph
        has none). Raises RuntimeError when the lock is busy: the caller's existing "the mark could not be asked"
        path counts it and says it."""
        lock = getattr(self._graph, "_step_lock", None)
        if lock is None:
            return None
        try:
            wait = float(os.environ.get("CC_NG_MARK_READ_WAIT_S", "") or 0.2)
            wait = wait if wait >= 0.0 and wait == wait else 0.2
        except ValueError:
            wait = 0.2
        if not lock.acquire(timeout=wait):
            raise RuntimeError("the step lock is busy: the cause mark was not read")
        return lock

    def _mark_ask_failed(self, what: str, exc: BaseException) -> None:
        """Count a failed question to the cause mark and say it: first and every 100th (no silent failure)."""
        with _MARK_ASK_LOCK:   # [2026-12-19 second review] reads run on several threads
            n = self.__dict__.get("mark_ask_failed", 0) + 1
            self.__dict__["mark_ask_failed"] = n
        if n == 1 or n % 100 == 0:
            logger.warning("surfacing: the cause mark could not be asked for %s (%s); %d such failures so far. "
                           "The warm reading is %s for this read.", what, type(exc).__name__, n,
                           "left out" if what in ("depths", "the queue's scan") else "left in its own order")

    def __init__(
        self,
        graph: Any,
        vector_db: Any,
        ces_config: CESConfig,
    ) -> None:
        self._graph = graph
        self._vector_db = vector_db
        self._cfg = ces_config.surfacing

        # Bounded priority queue (max-heap via __lt__ inversion)
        self._queue: List[_SurfacedItem] = []
        self._node_ids_in_queue: set = set()

        # Decay tracking — prevents double-decay when get_surfaced() and
        # after_step() are both called in the same logical step.
        self._last_decay_step: int = -1

        # Stats
        self._total_surfaced: int = 0

        # [2026-11-24] #1251: the self-tuning queue (in the node store). Switched from the config key, read live.
        self._selftune_warned: bool = False
        self._selftune_read_warned: bool = False
        try:
            self.sync_tuning()
        except BaseException as exc:  # noqa: BLE001 - a monitor that cannot start its queue still constructs
            if not isinstance(exc, Exception) and type(exc).__name__ != "PanicException":
                raise
            logger.error("surfacing_selftune could not be switched on at start (%s)", type(exc).__name__)

    # ── Public API ─────────────────────────────────────────────────────

    def after_step(self, step_result: Any) -> None:
        """Process a step result and update the surfacing queue.

        Should be called after each ``graph.step()``.  Scans fired nodes,
        scores them, and inserts into the bounded queue.  Also applies
        decay to existing entries.

        Note: fired nodes have already had their voltage reset to resting
        potential by ``graph.step()`` before this method is called.  We do
        NOT filter by current voltage — being in ``fired_node_ids`` already
        means the node exceeded its firing threshold during the step.

        Args:
            step_result: ``StepResult`` from ``graph.step()``.
        """
        # Decay existing entries
        self._decay_queue()

        # Process newly fired nodes
        for node_id in step_result.fired_node_ids:
            node = self._graph.nodes.get(node_id)
            if node is None:
                continue

            score = self._score_node(node_id, node)
            if score < self._cfg.min_confidence:
                continue

            resolved_item = self._resolve_item(node_id, node)
            if resolved_item is None:
                continue  # Nothing showable — neither her words nor her sight
            content, image_ref, metadata = resolved_item

            item = _SurfacedItem(
                node_id=node_id,
                score=score,
                content=content,
                metadata=metadata,
                image_ref=image_ref,
            )

            self._insert_item(item)
            self._total_surfaced += 1

    def _resolve_item(self, node_id: str, node: Any):
        """What a surfaced node shows: (content, image_ref, metadata), or None when there is nothing showable.
        [2026-11-23] moved out of after_step unchanged, so the native read (below) resolves the same way."""
        # Substrate-first, image-aware resolution (#410 / #82). The vdb is
        # fallback only; a vision node resolves to an image, not to nothing.
        db_entry = self._vector_db.get(node_id)
        content = ""
        image_ref: Optional[str] = None
        metadata: Dict[str, Any] = dict(getattr(node, "metadata", None) or {})
        try:
            from surface_resolver import resolve_surface_item
            resolved = resolve_surface_item(node, db_entry)
        except Exception:  # noqa: BLE001 - fail-safe: old vdb path for this node
            resolved = None
            if db_entry is not None:
                content = db_entry.get("content", "") or ""
                metadata = db_entry.get("metadata", {}) or {}
        if resolved is not None:
            if resolved.get("kind") == "image":
                image_ref = resolved.get("image_ref")
            else:
                content = resolved.get("content", "") or ""
            if db_entry is not None and not metadata:
                metadata = db_entry.get("metadata", {}) or {}
        if not content and not image_ref:
            return None
        return content, image_ref, metadata

    def _selftune_store(self) -> Any:
        """[2026-11-24] The node store when it carries a self-tuning queue, else None. Reads nothing else."""
        nodes = getattr(self._graph, "nodes", None)
        return nodes if getattr(nodes, "sf_configure", None) is not None else None

    def sync_tuning(self) -> bool:
        """[2026-11-24] Bring the node store's self-tuning queue in line with graph.config['surfacing_selftune'].
        The ONE place the queue is switched: called at construction and by the host on its own clock (the laptop
        daemon: before each save), never from a read. On a switch-on the learned ratio saved in
        graph.config['surfacing_threshold_ratio'] (when it is a finite number) is handed back to the queue.
        [2026-12-22] It also SAYS (log only, nothing written to the mind) when arrivals went void or the queue's
        step has stopped with arrivals open (_say_voids): this is the host's own clock, and a read must not log.
        Returns whether the queue is on afterwards."""
        graph_config = getattr(self._graph, 'config', {})
        want = bool(graph_config.get("surfacing_selftune"))
        nodes = self._selftune_store()
        if nodes is None:
            if want and not self._selftune_warned:
                self._selftune_warned = True
                logger.error("surfacing_selftune is on but the graph's node store has no self-tuning queue: "
                             "surfacing stays on the existing paths")
            return False
        # [2026-12-22 17:30] the switch is made under the graph's step lock (re-entrant): saying an arrival reads
        # "is the queue on" and speaks under that same lock, and a switch made beside it left that read stale
        lock = getattr(self._graph, "_step_lock", None)
        if lock is not None:
            with lock:
                self._switch_tuning(nodes, want, graph_config)
        else:
            self._switch_tuning(nodes, want, graph_config)
        self._say_voids(nodes)
        return want

    _VOID_WHY = {
        "void_gap": "a report of the cause mark left a gap in the response",
        "void_no_report": "a queue step went by with no report of the cause mark (if this keeps rising the mark or "
                          "the queue's own step has stopped: a stalled clock, LAW 8)",
        "void_load": "a checkpoint was loaded into the store during the response",
        "void_off": "the queue was switched off during the response",
        "void_partial": "a report of the cause mark did not read the response whole (more than one step at once, "
                        "or a node it could not read)",
        "void_reader": "the reader changed inside the response (another cause mark was put in the first one's "
                       "place, or the mark dropped its marks: another store, a clear)",
        # [2026-12-25 17:22, second outside review of the landing, finding 4]
        "void_line": "the arrival line was replaced under the hold (a checkpoint's line was put in its place)",
    }

    @staticmethod
    def _arrival_status(nodes: Any, rate: bool = False) -> Optional[Tuple[Dict[str, int], float, float]]:
        """[2026-12-22 21:40] The arrival outcome's counters, all from ONE call (NodeStore.sf_arrival_status):
        (counts by name, the engine step the mark last reported up to or NaN, the whole mind's rate or NaN unless
        `rate`: that one is a pass over every node row). None on a wheel without the function."""
        fn = getattr(nodes, "sf_arrival_status", None)
        if fn is None:
            return None
        pairs, ts, mind = fn(bool(rate))
        return {str(k): int(v) for k, v in pairs}, float(ts), float(mind)

    def _say_voids(self, nodes: Any) -> None:
        """[2026-12-22 19:57] A void arrival is on no node's count and in no watch's outcome: said out loud here,
        by cause, the first one and whenever a hundred more have come. Called from sync_tuning (the host's own
        clock, before each save), never from a read."""
        st = self._arrival_status(nodes)
        if st is None:
            if nodes.sf_stats()[0] and not self.__dict__.get("_old_wheel_said"):
                self.__dict__["_old_wheel_said"] = True
                logger.warning("Self-tuning surfacing queue: this ng_tract wheel is too old for the arrival "
                               "outcome's counters (it has no sf_arrival_status). Void arrivals and a stopped "
                               "queue step are NOT reported until the wheel is replaced.")
            return
        c = st[0]
        # [20:45, law review 20618] arrivals are open and the queue's own step has not run since the last sync:
        # nothing can settle or go void while it does not, so no void would ever be said. Said here, each time.
        # [2026-12-22 23:10, fifth outside review 5] the queue's step count comes from the SAME read as `open` (it
        # was a second read, of another moment)
        steps = int(c["queue_steps"]) if "queue_steps" in c else int(nodes.sf_stats()[2])
        was = self.__dict__.get("_voids_steps")
        if c["open"] and was == steps:
            logger.warning("Self-tuning surfacing queue: %d arrival(s) are open and the queue's own step has not "
                           "run since the last sync (still at step %d): the mind's clock may be stopped (LAW 8). "
                           "Nothing is settled or scored while it is.", c["open"], steps)
        self.__dict__["_voids_steps"] = steps
        seen = self.__dict__.setdefault("_voids_said", {})
        for k, why in self._VOID_WHY.items():
            n, old = c.get(k, 0), seen.get(k, 0)
            if n and (old == 0 or n // 100 > old // 100):
                logger.warning("Self-tuning surfacing queue: %d arrival(s) so far were VOID because %s. A void "
                               "arrival scores nobody; %d arrivals began in all.", n, why,
                               c["begun"] if "begun" in c else c.get("said", 0))
            if n < old or n:
                seen[k] = n

    def _switch_tuning(self, nodes: Any, want: bool, graph_config: Dict[str, Any]) -> None:
        """The switch itself (sync_tuning calls it, under the step lock when the graph has one)."""
        if bool(nodes.sf_stats()[0]) != want:
            saved = graph_config.get("surfacing_threshold_ratio") if want else None
            try:
                saved = float(saved) if saved is not None else None
            except (TypeError, ValueError):
                saved = None
            if saved is not None and saved == saved and saved not in (float("inf"), float("-inf")):
                nodes.sf_configure(want, saved)
            else:
                nodes.sf_configure(want)
            if want:
                self._restore_weights(nodes, graph_config.get("surfacing_tuned_weights"))

    def _restore_weights(self, nodes: Any, saved: Any) -> bool:
        """[2026-11-24] Hand the saved self-tuned weights (persist_tuning's dict) back to the queue's tuner. A
        missing or malformed record leaves the bootstrap values in force (one WARNING for a malformed one)."""
        if not isinstance(saved, dict):
            return False
        try:
            nodes.sf_restore_weights([float(x) for x in saved["values"]], [float(x) for x in saved["competence"]],
                                     [int(x) for x in saved["outcomes"]])
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("saved surfacing weights were not usable (%s): the bootstrap values stay in force",
                           type(exc).__name__)
            return False

    def tuned_weights(self) -> Optional[Dict[str, Any]]:
        """[2026-11-24] The salience weights and caps NeuroGraph is tuning for itself, with each one's competence and
        outcome count, or None while the self-tuning queue is not running. Read-only."""
        nodes = self._selftune_store()
        if nodes is None or not nodes.sf_stats()[0]:
            return None
        values, competence, outcomes, cycles, health = nodes.sf_weights()
        names = ("weight_voltage", "weight_excitability", "weight_he_membership", "excitability_cap", "he_membership_cap")
        out = {"values": [float(x) for x in values], "competence": [float(x) for x in competence],
               "outcomes": [int(x) for x in outcomes], "cycles": int(cycles),
               "last_mean_engagement": None if health is None else float(health), "names": list(names)}
        samples = getattr(nodes, "sf_weights_samples", None)     # [2026-11-24] shown nodes scored into the OPEN cycle
        if samples is not None:
            out["samples_in_cycle"] = int(samples())
        return out

    @staticmethod
    def _turn_of(node_id: str) -> str:
        """[2026-12-08] The turn a node id belongs to (the id up to "::tree::" / "::window::"), else the id itself;
        the same rule as ng_tract surfacing.rs thing_of."""
        cuts = [i for i in (node_id.find("::tree::"), node_id.find("::window::")) if i >= 0]
        return node_id[:min(cuts)] if cuts else node_id

    def _selftune_surfaced(self, max_items: int) -> Optional[List[Dict[str, Any]]]:
        """[2026-11-24] The self-tuning queue's active items, warmest first. None = the key is off, the queue is
        not running, or the node store has no such queue: the caller uses the other paths. Read-only."""
        if not getattr(self._graph, 'config', {}).get("surfacing_selftune"):
            return None
        nodes = self._selftune_store()
        if nodes is None or not nodes.sf_stats()[0]:
            return None
        results: List[Dict[str, Any]] = []
        # [2026-12-23 01:58, eighth outside review 1] each item comes WITH its node (sf_queue_nodes: a reference
        # bound to the node the queue checked). Before, the id was looked up again by name, and a node made
        # under it in between was shown with the gone node's warmth. A node that goes while it is being read
        # answers KeyError: it is left out and counted, never another node shown.
        for node, node_id, warmth, _surfaced_at, _steps, _engaged in nodes.sf_queue_nodes():
            try:
                resolved_item = self._resolve_item(node_id, node)
                node.threshold          # still that node after the read (the resolver may fall back to the vdb)
            except KeyError:
                self.__dict__["_surfaced_gone"] = self.__dict__.get("_surfaced_gone", 0) + 1
                continue
            if resolved_item is None:
                continue
            content, image_ref, metadata = resolved_item
            entry: Dict[str, Any] = {"node_id": node_id, "content": content, "score": round(warmth, 4)}
            if image_ref:
                entry["image_ref"] = image_ref
            if self._cfg.include_metadata:
                entry["metadata"] = metadata
            results.append(entry)
        results.sort(key=lambda e: e["score"], reverse=True)
        return results[:max_items]

    def persist_tuning(self) -> Optional[float]:
        """[2026-11-24] Copy the self-tuning queue's learned threshold ratio into graph.config, where a save
        carries it. Returns the ratio written, or None while the queue is not running. Called by the host before
        a save, after sync_tuning()."""
        nodes = self._selftune_store()
        if nodes is None:
            return None
        stats = nodes.sf_stats()
        if not stats[0]:
            return None
        ratio = float(stats[1])
        self._graph.config["surfacing_threshold_ratio"] = ratio
        values, competence, outcomes, _cycles, _health = nodes.sf_weights()
        self._graph.config["surfacing_tuned_weights"] = {
            "values": [float(x) for x in values], "competence": [float(x) for x in competence],
            "outcomes": [int(x) for x in outcomes]}
        return ratio

    def tuning_stats(self) -> Optional[Dict[str, Any]]:
        """[2026-11-24] The self-tuning queue's counters, or None while it is not running. Read-only."""
        nodes = self._selftune_store()
        if nodes is None:
            return None
        # [2026-12-22 23:10, fifth outside review 5] the arrival status is read FIRST and says itself whether the
        # queue is on: "on" and the arrival counts are of one moment (before: on=True could stand beside the void
        # its own switch-off had just counted)
        st = self._arrival_status(nodes, rate=True)
        on, ratio, steps, surfaced, engaged, expired, active = nodes.sf_stats()
        if st is not None and "on" in st[0]:
            on = bool(st[0]["on"])
            steps = int(st[0].get("queue_steps", steps))
        if not on:
            return None
        watching, scored, unused, dropped, eng_sum = nodes.sf_engagement()
        # [2026-12-23 01:58] "items_gone_while_read": items whose node went while this monitor was reading what to
        # show (left out, never another node shown)
        return {"on": True, "items_gone_while_read": int(self.__dict__.get("_surfaced_gone", 0)),
                "threshold_ratio": float(ratio), "steps": int(steps), "total_surfaced": int(surfaced),
                "total_engaged": int(engaged), "total_expired": int(expired), "queue_size": int(active),
                "watching": int(watching), "total_scored": int(scored), "total_unused": int(unused),
                "watch_dropped": int(dropped),
                "mean_engagement": (float(eng_sum) / int(scored)) if scored else None,
                "outcome": self._outcome_stats(nodes, st),
                "cue_not_passed": int(self.__dict__.get("_cue_not_passed", 0))}

    @staticmethod
    def _outcome_stats(nodes, st=None) -> Optional[Dict[str, Any]]:
        """[2026-12-21] What the watches' outcomes were made of, and how the arrivals ended.
        [2026-12-22 21:40] Every number is from ONE call (NodeStore.sf_arrival_status), so no two of them are from
        different moments. On a wheel without that function: {"wheel_too_old": why}.
        "counted_later" = arrivals a watched node took part in; "no_such_arrival" = a firing whose cause is no
        arrival that the watch met (the Tonic's thread, replay, an arrival said before the showing or whose response
        is over). An arrival is counted on the nodes and given to the watches ONCE, when its response has been read
        whole by one reader; void = it could not be: on no node's count, in no watch's outcome. A void share that
        stays high starves the tuner without any error: read void / said in every run."""
        if st is None:
            st = SurfacingMonitor._arrival_status(nodes, rate=True)
        if st is None:
            return {"wheel_too_old": "this ng_tract wheel has no sf_arrival_status: the arrival outcome's "
                                     "counters cannot be read"}
        c, ts, mind = st
        void = sum(c.get(k, 0) for k in SurfacingMonitor._VOID_WHY)   # .get: a wheel before void_cues_full
        begun = c["begun"] if "begun" in c else c["said"]             # a wheel before the re-form said arrivals
        return {
            "firings_reported": c["seen_fires"], "counted_later": c["counted_later"],
            "not_after_showing": c["out_before"], "cues_own_cause": c["out_cue"], "no_cause": c["out_unmarked"],
            "no_such_arrival": c["out_no_arrival"], "mark_read_to": (None if ts != ts else ts),
            "arrivals": {
                # [2026-12-26 00:10] nobody says an arrival: it BEGINS where the first piece of a hand-over to the arrival
                # line lands (its occurrence), and a later piece of that hand-over CONTINUES it
                "begun": begun, "refused": c["refused"],
                "dropped_at_cap": c["dropped"],
                # [2026-12-26, design s32 Part A] records the pass saw begin and took no hold for: no open watch
                # met them; they state no channel (nothing is read of them)
                "begun_unwatched": c.get("begun_unwatched", 0), "begun_no_channel": c.get("begun_no_channel", 0),
                # parts whose occurrence the queue does not hold, by what the record says; parts that carry the bit
                # (distinct occurrences contributed to the firing: credited to the one carried, counted here)
                "parts_unheld": {"no_channel": c.get("parts_no_channel", 0), "not_held": c.get("parts_not_held", 0),
                                 "no_record": c.get("parts_no_record", 0)},
                "parts_carrying_more_than_one_occurrence": c.get("parts_ambiguous", 0),
                # showings whose cue named a cause and no occurrence (kept nowhere); queue steps the delivery pass
                # did not come before (nothing is read on them)
                "cues_no_occurrence": c.get("cues_no_occurrence", 0),
                "queue_steps_without_pass": c.get("queue_steps_without_pass", 0),
                # [2026-12-26, design s32 Part A] how the HELD occurrences ended, read from the line's record at
                # settlement ("complete": its last piece was released; "interrupted": the line was replaced or its
                # release broke off)
                "ended_complete": c.get("ended_complete", 0), "ended_interrupted": c.get("ended_interrupted", 0),
                # [addendum 5] an interrupted arrival reads no absence: (watch, arrival) pairs where the watch took
                # no part in an interrupted arrival and so left it out of its count of arrivals met
                "watches_left_an_interrupted_arrival_out": c.get("interrupted_left_out", 0),
                # parts of an open arrival's cause from a firing of ANOTHER door than the arrival's (replay seeds
                # an open prompt's cause again under the re-lived door): credited to no arrival, by that door
                "parts_other_door": {"not_recorded": c.get("parts_door_not_recorded", 0),
                                     "edge": c.get("parts_door_edge", 0), "thread": c.get("parts_door_thread", 0),
                                     "relived": c.get("parts_door_relived", 0), "mixed": c.get("parts_door_mixed", 0)},
                # parts of settled arrivals BY HAND: while first contact alone had presented the cause; after the
                # deposit hand had landed it too (the second presentation). Read apart.
                "parts_first_contact": c.get("parts_first_contact", 0),
                "parts_after_deposit": c.get("parts_after_deposit", 0),
                "deposit_landings": c.get("deposit_landings", 0),
                # [2026-12-26, design s32 A9] observation readiness runs from the hand-over: deposits of a held cause
                # that came before its first contact (they make no part an after-deposit one); occurrences held and
                # not begun now, ended without ever beginning, let go before they began (a load, the queue off, the
                # line replaced); of the open steps, those on which the line was off or held
                "deposits_before_first_contact": c.get("deposits_before_first_contact", 0),
                "held_not_begun": c.get("held_not_begun", 0), "ended_never_begun": c.get("ended_never_begun", 0),
                "let_go_not_begun": c.get("let_go_not_begun", 0),
                "open_steps_line_paused": c.get("open_steps_line_paused", 0),
                # how long settled arrivals stood open, first landing to end, in engine steps
                "open_steps_longest": c.get("open_steps_longest", 0), "open_steps_sum": c.get("open_steps_sum", 0),
                # queue steps on which two open occurrences shared a cause: their parts count for both
                "steps_two_occurrences_shared_a_cause": c.get("steps_two_occurrences_shared_a_cause", 0),
                # watches held open past one response from the first landing of an arrival they met (a long one)
                "watches_held_longer": c.get("watches_held_longer", 0),
                "open": c["open"], "settled": c["settled"], "void": void,
                "void_share": (void / float(begun)) if begun else None,
                "void_mark_left_a_gap": c["void_gap"], "void_no_report_in_a_queue_step": c["void_no_report"],
                "void_checkpoint_loaded": c["void_load"], "void_queue_switched_off": c["void_off"],
                "void_report_not_whole": c["void_partial"], "void_reader_changed": c["void_reader"],
                "void_line_replaced": c.get("void_line", 0),
                "parts_counted": c["parts_counted"], "parts_own_cue": c["parts_cue"],
                "parts_for_a_gone_node": c["parts_stale"], "parts_for_no_open_arrival": c["parts_no_arrival"],
                "parts_after_the_response": c["parts_after_response"],
                "parts_from_another_reader": c.get("parts_other_reader", 0),
                "parts_thrown_away_waiting": c.get("parts_dropped", 0),
                "parts_let_go_with_void": c["void_parts"], "watches_that_met_a_void": c["void_watches"],
                "watches_never_bound": c["unbound"], "cues_told": c["cues_told"],
                # [addendum 16] numbers a watch kept for a hold that was not there yet and that closed with it
                "cues_let_go_untold": c.get("cues_let_go_untold", 0),
                # numbers of showings for an occurrence nobody holds (settled, however long ago; void; begun with nothing
                # shown; made before the queue came on): counted at the next pass, no watch is touched
                "cues_for_no_held_arrival": c.get("cues_for_no_held_arrival", 0),
                "made_before_the_queue_came_on": c.get("made_before_on", 0),
                # [2026-12-27, outside review 7 M1] made on the very stamp it came on at, or before the line's first pass: not taken
                "made_on_the_stamp_the_queue_came_on_at": c.get("made_on_start", 0),
                "watches_closed_node_replaced": c["replaced"],
                # [2026-12-23 00:10] a queue item or cooldown whose id now names another node; and decisions the
                # queue took by NAME because it did not know the node (should stay 0 on a running mind)
                "queue_items_closed_node_replaced": c.get("replaced_items", 0),
                "queue_decisions_by_name": c.get("by_name", 0),
                # [2026-12-23 01:33] items a queue READ left out: their node was gone or another by then
                "queue_items_left_out_of_a_read": c.get("queue_read_left_out", 0),
                # [2026-12-23 11:47] stamps assigned on a node with no firing (state only). Above 0 on a running
                # mind: a Python line is firing nodes by assignment and those firings are NOT in the firing record
                "last_firing_stamps_assigned_no_firing_record": c.get("stamps_assigned", 0),
                # [2026-12-25] NodeStore.fire never declines: calls it refused for an id the store does not hold
                # (raised in the step), and values held aside (not the column's type) a firing cleared or read
                "firings_refused_unknown_node": c.get("fire_unknown", 0),
                "firings_over_a_value_held_aside": c.get("fire_held_aside", 0),
                "watches_closed_checkpoint_loaded": c["closed_load"],
                "node_counts_mended": c["arr_mended"], "mind_rate": mind},
            "reports_thrown_away": c["notes_dropped"],
            "firings_not_reported": c["fires_unreported"], "reports_repeated": c["repeat_reports"],
            "watches_met_no_arrival": c["no_arrival"]}

    def note_shown(self, node_ids: List[str], learn: bool = True, cue_source: Optional[int] = None,
                   cue_occurrence: Optional[int] = None) -> int:
        """[2026-11-24] The host actually showed these nodes (whichever path surfaced them): have each watched for
        its window, so what becomes of it is scored (engagement_scores). An explicit host call, never made from a
        read. `learn`: these nodes were ranked by the salience weights (the fired reading), so their outcomes also
        teach the weights' tuner; False = scored only (a node another path chose, e.g. the cue-driven recall).
        Returns how many watches were added; 0 while the self-tuning queue is not running.
        [2026-12-21] `cue_source`: the number of the cause of the cue these were shown for (the host has it from
        cc_ng_organism.cc_cue_cause); the tuner leaves out what that cause itself brings up afterwards.
        [2026-12-26, design s32 Part A] `cue_occurrence`: the number the arrival line gave the cue's own hand-over
        (what cc_arrive put in the request's receipt). The tuner holds occurrences by number: a cue with a cause and no
        occurrence is counted there (cues_no_occurrence) and leaves nothing out."""
        nodes = self._selftune_store()
        if nodes is None or not node_ids:
            return 0
        ids = [str(n) for n in node_ids if n]
        ts = int(getattr(self._graph, 'timestep', 0))
        cue = None if cue_source is None else int(cue_source)
        occ = None if cue_occurrence is None else int(cue_occurrence)
        if not learn:
            try:
                return int(nodes.sf_watch(ids, ts, cue, occ))
            except TypeError:
                self._note_old_wheel()
                return int(nodes.sf_watch(ids))
        try:
            import ng_tract
            watch = getattr(ng_tract, "surfacing_watch", None)
            he_cls = getattr(ng_tract, "HyperedgeStore", None)
        except Exception:  # noqa: BLE001
            watch = he_cls = None
        if watch is None:
            return int(nodes.sf_watch(ids))             # watched and scored, without the inputs the weights learn from
        hes = self._graph.hyperedges
        he_arg = hes if (he_cls is not None and isinstance(hes, he_cls)) else None
        try:
            return int(watch(nodes, he_arg, ids, ts, cue, occ))
        except TypeError:
            self._note_old_wheel()
            return int(watch(nodes, he_arg, ids, ts))

    def _note_old_wheel(self) -> None:
        """[2026-12-21] The wheel's watch functions do not take the cue's cause: counted (tuning_stats
        "cue_not_passed"), said once."""
        n = self.__dict__["_cue_not_passed"] = int(self.__dict__.get("_cue_not_passed", 0)) + 1
        if n == 1:
            logger.warning("The self-tuning surfacing queue was not told the cue's cause: this ng_tract wheel's watch "
                           "functions do not take it. Its outcomes cannot leave the cue's own cause out.")

    def engagement_scores(self, drain: bool = False) -> List[Dict[str, Any]]:
        """[2026-11-24] What became of each surfaced node whose window has closed, oldest first: its fires above its
        own running rate (`excess`), the graded `engagement` in -1..1, whether a recall sweep reached it (`cue`), and
        `source` ("queue" = it entered the self-tuning queue, "shown" = the host showed it). `drain` empties the
        list. [] while the queue is not running."""
        nodes = self._selftune_store()
        if nodes is None:
            return []
        # [2026-12-22] on a wheel with the arrival outcome the fifth number is the node's usual rate of taking part
        # in an arrival (the mean over the arrivals the watch met); before, its firing rate when it was surfaced
        # [2026-12-26 00:10] asked by the status read that came with the arrival outcome (it was asked by sf_arrival, the
        # saying function, which is deleted: the key would have flipped silently)
        key = "usual_rate_per_arrival" if hasattr(nodes, "sf_arrival_status") else "rate_when_surfaced"
        out = []
        for row in nodes.sf_scores(bool(drain)):
            nid, ex, en, fires, rate, cue, src = row[:7]
            d = {"node_id": nid, "excess": float(ex), "engagement": float(en), "fires": int(fires),
                 key: float(rate), "cue": bool(cue), "source": "shown" if src == 1 else "queue"}
            if len(row) >= 11:
                # the arrivals this watch met and took part in; and, apart, the LONG ones among them (arrivals that
                # went on arriving after their first landing: a far longer window to take part in)
                d["arrivals"], d["taken_part"], d["arrivals_long"], d["taken_part_long"] = (int(x) for x in row[7:11])
            if len(row) >= 12:
                # [2026-12-26, brief addenda 4 and 5] the arrivals whose occurrence ended INTERRUPTED, apart: those
                # this watch took part in (they count, and are among "arrivals"), and those it took no part in
                # (LEFT OUT of "arrivals": an interrupted arrival reads no absence). And the arrivals taken part in
                # BY HAND (the part came while first contact alone had presented the cause / after the deposit hand
                # had landed it too)
                (d["taken_part_interrupted"], d["interrupted_left_out"], d["taken_part_first_contact"],
                 d["taken_part_after_deposit"]) = (int(x) for x in row[11])
            out.append(d)
        return out

    def _native_surfaced(self, max_items: int) -> Optional[List[Dict[str, Any]]]:
        """[2026-11-23] The queue read from the spike stamps (ng_tract.surfacing_scan). None = the key is off or the
        native read is not available: the caller uses the pushed queue as before."""
        # [2026-12-19 second review] this thread's notes start clean on EVERY read: an early return below must not leave
        # an earlier read's mark, cause or one-place note for the merge
        self._mark_in_force = None
        self._cause_in_force = None
        self._one_place_in_force = False
        graph_config = getattr(self._graph, 'config', {})
        if not graph_config.get("surfacing_native_scan"):
            return None
        try:
            import ng_tract
        except Exception:  # noqa: BLE001
            ng_tract = None
        scan = getattr(ng_tract, "surfacing_scan", None)
        nodes = self._graph.nodes
        store_cls = getattr(ng_tract, "NodeStore", None)
        if scan is None or store_cls is None or not isinstance(nodes, store_cls):
            if not getattr(self, "_native_scan_warned", False):
                self._native_scan_warned = True
                logger.error("surfacing_native_scan is on but %s: the surfacing queue stays on the pushed path",
                             "the installed ng_tract has no surfacing_scan" if scan is None
                             else "the graph's node store is not native")
            return None
        hes = self._graph.hyperedges
        he_cls = getattr(ng_tract, "HyperedgeStore", None)
        decay_rate = graph_config.get("surfacing_decay_rate", self._cfg.decay_rate)
        min_confidence = graph_config.get("surfacing_min_confidence", self._cfg.min_confidence)
        # More candidates than items: a fired node with nothing showable (a bare node) is passed over. Review
        # 2026-11-23: the window widens until max_items are showable or the queue is exhausted, so a long run of
        # unshowable nodes at the top cannot leave the result short.
        he_arg = hes if (he_cls is not None and isinstance(hes, he_cls)) else None
        top_n = max(int(max_items) * 8, 32)
        # [2026-11-24] #1251: while NeuroGraph's own tuner runs, the scan ranks with the weights and caps it has
        # learned; otherwise the config's bootstrap weights and the formula's caps, exactly as before.
        w_v, w_e, w_h = (float(self._cfg.weight_voltage), float(self._cfg.weight_excitability),
                         float(self._cfg.weight_he_membership))
        caps: tuple = ()
        tuned = self.tuned_weights() if graph_config.get("surfacing_selftune") else None
        if tuned is not None:
            w_v, w_e, w_h, exc_cap, he_cap = tuned["values"]
            caps = (float(exc_cap), float(he_cap))
        # [2026-11-29] SQ11 P3: graph.config['surfacing_rise_weight'] > 0 adds the rise term (how unusual this
        # firing is for the node, from its own running rate; ng_tract surfacing.rs). 0 / absent = the call as before.
        rise: Dict[str, float] = {}
        try:
            _w_r = float(graph_config.get("surfacing_rise_weight") or 0.0)
        except (TypeError, ValueError):
            _w_r = 0.0
        if _w_r > 0.0:
            try:
                _r0 = float(graph_config.get("surfacing_rise_r0") or 0.02)
            except (TypeError, ValueError):
                _r0 = 0.02
            rise = {"w_r": _w_r, "r0": _r0 if _r0 > 0.0 else 0.02}
            if not caps:
                caps = (2.0, 10.0)   # the formula's own caps, so the keywords follow them
        # [2026-12-06] SQ11: graph.config['surfacing_mark_admit'] hands the scan the graph's cause mark, so a firing
        # enters the queue only when it traces to a cause (an experience, a concept it reactivated, the Tonic's own
        # thread) within the mark's depth; what the cause stimulated itself (depth 0) stays out. Off / no mark on the
        # graph = the call as before.
        mark_kw: Dict[str, Any] = {}
        # [2026-12-06 review, Grok 4.7] the mark is checked for itself (its type, and that this wheel's scan takes it)
        # and is never dropped by the rise term's fallback below; every way it can be missing is said once, by name.
        self._mark_in_force = None
        if graph_config.get("surfacing_mark_admit"):
            _st = getattr(self._graph, "__dict__", {}).get("_cc_cause_state")
            _mk = _st[1] if isinstance(_st, tuple) and len(_st) == 2 else None
            _mcls = getattr(ng_tract, "EvokedMark", None)
            _why = None
            if _mk is None:
                _why = "the graph carries no cause mark (CC_NG_HOMEO_CAUSE off?)"
            elif _mcls is None or not isinstance(_mk, _mcls):
                _why = "what the graph carries is not an ng_tract.EvokedMark"
            elif "mark" not in (getattr(scan, "__text_signature__", None) or ""):
                _why = "the installed ng_tract's surfacing_scan does not take a mark"
            if _why is None:
                mark_kw = {"mark": _mk}
                self._mark_in_force = _mk
                if not caps:
                    caps = (2.0, 10.0)
            elif not getattr(self, "_mark_warned", False):
                self._mark_warned = True
                logger.error("surfacing_mark_admit is on but %s: the queue admits every firing as before", _why)
        # [2026-12-08] SQ11: read by cause (the present cause's firings first, the rest after) and one place per idea.
        # Both are the scan's own work; here only the two keywords. Off / absent = the call as before.
        shape_kw: Dict[str, Any] = {}
        self._cause_in_force = None
        self._one_place_in_force = False
        _want_cause = bool(graph_config.get("surfacing_by_cause"))
        _want_one = bool(graph_config.get("surfacing_one_place"))
        if _want_cause or _want_one:
            if "one_place" not in (getattr(scan, "__text_signature__", None) or ""):
                if not getattr(self, "_shape_warned", False):
                    self._shape_warned = True
                    logger.error("surfacing_by_cause / surfacing_one_place is on but the installed ng_tract's "
                                 "surfacing_scan takes neither: the queue is ordered as before")
            else:
                _src = getattr(self._graph, "__dict__", {}).get("_surfacing_cause")
                if _want_cause and mark_kw and isinstance(_src, int) and not isinstance(_src, bool):
                    shape_kw["source"] = _src
                    self._cause_in_force = _src
                elif _want_cause and not mark_kw and not getattr(self, "_cause_warned", False):
                    self._cause_warned = True
                    logger.error("surfacing_by_cause is on but no cause mark is in force (surfacing_mark_admit off?): "
                                 "the queue is not read by cause")
                if _want_one:
                    shape_kw["one_place"] = True
                    self._one_place_in_force = True
                    # [2026-12-08 review, Grok 4.7] without a mark a turn is still one entry, but nothing says which
                    # node an entry came through, so nothing shares out: said once
                    if not mark_kw and not getattr(self, "_one_warned", False):
                        self._one_warned = True
                        logger.error("surfacing_one_place is on but no cause mark is in force (surfacing_mark_admit "
                                     "off?): a turn takes one place, turns through one concept do not share out")
                    if not caps:
                        caps = (2.0, 10.0)
        results: List[Dict[str, Any]] = []
        _lk = None
        while True:
            try:
                # the scan READS the mark: under the step lock, for the length of the one call (law review 19c)
                _lk = self._mark_lock_take() if mark_kw else None
                try:
                    rows, skipped = scan(nodes, he_arg, int(getattr(self._graph, 'timestep', 0)), float(decay_rate),
                                         float(min_confidence), w_v, w_e, w_h,
                                         top_n, float(self._cfg.min_confidence), *caps, **rise, **mark_kw, **shape_kw)
                finally:
                    if _lk is not None:
                        _lk.release()
                        _lk = None
            except RuntimeError as exc:
                if "step lock is busy" not in str(exc):
                    raise
                # the mark could not be read: nothing unmarked is shown in its place (counted, said)
                self._mark_ask_failed("the queue's scan", exc)
                self._native_scan_skipped = 0
                return []
            except TypeError:
                if not rise:
                    raise
                # a wheel without the rise term: say so once, and rank as before
                if not getattr(self, "_rise_warned", False):
                    self._rise_warned = True
                    logger.error("surfacing_rise_weight is set but the installed ng_tract has no rise term: "
                                 "the queue is ranked without it")
                rise = {}
                continue
            self._native_scan_skipped = int(skipped)
            results = []
            for node_id, score, _age in rows:
                if len(results) >= max_items:
                    break
                node = nodes.get(node_id)
                if node is None:
                    continue
                resolved_item = self._resolve_item(node_id, node)
                if resolved_item is None:
                    continue
                content, image_ref, metadata = resolved_item
                entry: Dict[str, Any] = {"node_id": node_id, "content": content, "score": round(score, 4)}
                if image_ref:
                    entry["image_ref"] = image_ref
                if self._cfg.include_metadata:
                    entry["metadata"] = metadata
                results.append(entry)
            if len(results) >= max_items or len(rows) < top_n:
                break
            top_n *= 4
        return results

    def get_surfaced(self, max_items: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return the top surfaced items sorted by score.

        Applies decay before reading so that scores reflect elapsed steps
        since the last ``after_step()`` call.  This prevents stale concepts
        from being injected into the prompt at their pre-decay score when
        ``assemble()`` runs before the next ``after_step()``.

        Args:
            max_items: Maximum items to return.  Defaults to
                ``ces_config.surfacing.max_surfaced``.

        Returns:
            List of dicts with node_id, content, metadata, score.
        """
        # Decay before read — fixes lifecycle ordering where assemble()
        # reads the queue before afterTurn() applies decay, causing
        # stale concepts to persist at inflated scores.
        if max_items is None:
            max_items = self._cfg.max_surfaced
        # [2026-11-24] #1251: key off / queue not running -> None -> the paths below. A failure in this read (a
        # Rust panic included) is logged once and the existing paths answer: it never replaces them with an error.
        try:
            tuned = self._selftune_surfaced(max_items)
        except BaseException as exc:  # noqa: BLE001
            if not isinstance(exc, Exception) and type(exc).__name__ != "PanicException":
                raise
            tuned = None
            if not self._selftune_read_warned:
                self._selftune_read_warned = True
                logger.error("the self-tuning surfacing queue could not be read (%s): the existing paths are used",
                             type(exc).__name__)
        native = self._native_surfaced(max_items)   # [2026-11-23] key off / not native -> None -> the queue below
        # [2026-12-06 review, Grok 4.7] with the mark as the queue's admission, the self-tuned reading (what is warm
        # and has not fired) keeps only nodes the mark holds at depth 1 or more: it never saw the mark, and an empty
        # evoked reading must not be filled with unmarked nodes.
        _mk = getattr(self, "_mark_in_force", None)
        if tuned is not None and native is not None and _mk is not None and tuned:
            try:
                _lk2 = self._mark_lock_take()
                try:
                    _d = _mk.depths(self._graph.nodes, [t["node_id"] for t in tuned], int(getattr(self._graph, "timestep", 0)))
                finally:
                    if _lk2 is not None:
                        _lk2.release()
                tuned = [t for t, d in zip(tuned, _d) if int(d) >= 1]
            except Exception as exc:  # noqa: BLE001 -- the mark is busy or the read failed: show nothing unmarked
                self._mark_ask_failed("depths", exc)
                tuned = []
        if tuned is not None:
            # [2026-11-24] two readings of what is on the mind, shown side by side (CES: sources are concatenated,
            # not either/or): what fired lately, ranked by the self-tuned weights, and what is warm and has not
            # fired. They take turns, the fired reading first; a node in both is shown once.
            if native is None:
                return tuned
            merged: List[Dict[str, Any]] = []
            seen: set = set()
            _one = bool(getattr(self, "_one_place_in_force", False))
            _cause = getattr(self, "_cause_in_force", None)
            if _one or _cause is not None:
                # [2026-12-08] read by cause / one place per idea: the fired reading keeps the order the scan gave
                # it (review, Grok 4.7: a pooled turn's place is the scan's to say; asking the mark about the one
                # member shown can put it in the wrong part). The warm reading follows it, the present cause's
                # items first; with one place per idea a turn already shown is not shown again.
                merged = list(native)
                seen = {e["node_id"] for e in merged}
                turns: set = {self._turn_of(i) for i in seen} if _one else set()
                warm: List[Dict[str, Any]] = []
                for e in tuned:
                    if e["node_id"] in seen:
                        continue
                    if _one:
                        _t = self._turn_of(e["node_id"])
                        if _t in turns:
                            continue
                        turns.add(_t)
                    seen.add(e["node_id"])
                    warm.append(e)
                if _cause is not None and _mk is not None and warm:
                    try:
                        _lk3 = self._mark_lock_take()
                        try:
                            _s = _mk.sources(self._graph.nodes, [e["node_id"] for e in warm],
                                             int(getattr(self._graph, "timestep", 0)))
                        finally:
                            if _lk3 is not None:
                                _lk3.release()
                        warm = [e for e, x in zip(warm, _s) if int(x) == _cause] + \
                               [e for e, x in zip(warm, _s) if int(x) != _cause]
                    except Exception as exc:  # noqa: BLE001 -- the mark is busy: the warm order stands
                        self._mark_ask_failed("sources", exc)
                return (merged + warm)[:max_items]
            for k in range(max(len(native), len(tuned))):
                for src in (native, tuned):
                    if k < len(src) and src[k]["node_id"] not in seen:
                        seen.add(src[k]["node_id"])
                        merged.append(src[k])
            return merged[:max_items]
        if native is not None:
            return native

        self._decay_queue()

        # Sort by score descending
        sorted_items = sorted(self._queue, key=lambda x: x.score, reverse=True)

        results = []
        for item in sorted_items[:max_items]:
            entry: Dict[str, Any] = {
                "node_id": item.node_id,
                "content": item.content,
                "score": round(item.score, 4),
            }
            if item.image_ref:
                entry["image_ref"] = item.image_ref  # #82: /assemble injects the picture
            if self._cfg.include_metadata:
                entry["metadata"] = item.metadata
            results.append(entry)

        return results

    def format_context(
        self, surfaced_items: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Format surfaced items as a context block for prompt injection.

        Args:
            surfaced_items: Items to format.  If ``None``, calls
                ``get_surfaced()`` automatically.

        Returns:
            Formatted context block string, or empty string if nothing
            surfaced.
        """
        if surfaced_items is None:
            surfaced_items = self.get_surfaced()

        if not surfaced_items:
            return ""

        lines = ["[NeuroGraph Surfaced Knowledge]"]
        for item in surfaced_items:
            content = item.get("content", "")
            score = item.get("score", 0.0)
            if not content and item.get("image_ref"):
                # A frame she saw is surfacing. Name that a picture is attached —
                # never what is in it (LAW 7). The image itself rides in the messages.
                lines.append(f"- [something you saw — image attached] (salience: {score:.2f})")
                continue
            # Items render WHOLE (#812): no length cut here. Whatever the resolver
            # produced is what the context block carries; if a size budget is ever
            # needed it drops whole lowest-salience items, it does not clip one.
            # Salience, NOT a probability: _score_node()'s designed range is
            # ~[0.8, 1.8] (floored >=0.8 for any fired node -- see its
            # docstring). The old "(confidence: {score:.0%})" rendering
            # produced ">100% confidence" strings that read as fictitious and
            # eroded consumer trust in the whole block (Condensate CC,
            # 2026-07-07). Honest label + raw value, no unit lie.
            lines.append(f"- {content} (salience: {score:.2f})")

        return "\n".join(lines)

    def clear(self) -> None:
        """Empty the surfacing queue."""
        self._queue.clear()
        self._node_ids_in_queue.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Return surfacing statistics."""
        scores = [item.score for item in self._queue]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        return {
            "total_surfaced": self._total_surfaced,
            "queue_depth": len(self._queue),
            "avg_score": round(avg_score, 4),
        }

    # ── Internal ───────────────────────────────────────────────────────

    def _score_node(self, node_id: str, node: Any) -> float:
        """Compute a composite relevance score for a fired node.

        Weights read from CES SurfacingConfig (bootstrap defaults: 0.5/0.3/0.2).
        They are bootstrap values. NeuroGraph tunes its own weights and
        thresholds, using the per-parameter competence PATTERN that Elmer's
        TuningSocket is the reference for; Elmer does not write them (LAW 1,
        punch #222). No self-tuner for these three weights is built yet
        (punch #1251).

        Components:
        - voltage_normalized = effective_voltage / node.threshold (capped at 2.0)
        - excitability = node.intrinsic_excitability (capped at 2.0)
        - he_membership = number of hyperedges containing this node / 10 (capped at 1.0)

        Note: ``graph.step()`` resets fired nodes' voltage to resting potential
        before this method is called, so we use ``max(voltage, threshold)`` as
        the effective voltage — fired nodes reached at least their threshold.
        This floors voltage_norm at 1.0 for EVERY fired node (effective_voltage
        is never below threshold), so the design range for voltage_norm and
        excitability is [1.0, 2.0], not [0, 1.0] -- a bare-minimum fired node
        with default (1.0) excitability and no hyperedge membership scores
        0.5*1.0 + 0.3*1.0 + 0.2*0 = 0.8 (see test_ces.py's own comment), and
        the ceiling for a strongly-firing, highly-excitable, densely-connected
        node is 0.5*2.0 + 0.3*2.0 + 0.2*1.0 = 1.8. [2026-07-05] CC: I initially
        misread this as a bug (weights summing to 1.0 implying [0,1]-normalized
        inputs) and capped both at 1.0 -- that broke test_higher_voltage_higher_score
        outright (voltage_norm becomes CONSTANT 1.0 for every fired node, since
        effective_voltage/threshold >= 1.0 always) and is not what's happening
        here: the >100% "confidence" values are the intended salience range,
        not an arithmetic bug. Reverted. The real issue, if any, is that
        format_context() labels this a "confidence" and formats it as a percent
        (implying a bounded probability) when it's actually an unbounded-above-
        0.8 salience score -- a display/labeling question, not a scoring one.
        """
        effective_voltage = max(node.voltage, node.threshold)
        voltage_norm = min(effective_voltage / max(node.threshold, 0.01), 2.0)
        excitability = min(node.intrinsic_excitability, 2.0)

        # Count hyperedge memberships. Snapshot under the Graph's step lock so a
        # concurrent graph.step() (prune/sprout mutates graph.hyperedges under
        # _step_lock) can't change the dict mid-iteration -- same race as
        # lenia/graph_substrate.py's _hyperedge_similarity (fixed 2026-07-05),
        # just not yet observed crashing here since after_step() runs on every
        # single graph.step(), a much shorter window per call than Lenia's
        # multi-hour populate(), but the same unguarded iteration.
        _lock = getattr(self._graph, '_step_lock', None)
        _mc = getattr(self._graph.hyperedges, 'membership_count', None)   # [2026-10-18] H1 native store
        if _mc is not None:
            if _lock is not None:
                with _lock:
                    he_count = _mc(node_id)
            else:
                he_count = _mc(node_id)
        else:
            if _lock is not None:
                with _lock:
                    _hes = list(self._graph.hyperedges.values())
            else:
                _hes = list(self._graph.hyperedges.values())
            he_count = 0
            for he in _hes:
                if node_id in getattr(he, 'member_nodes', getattr(he, 'member_node_ids', [])):
                    he_count += 1
        he_norm = min(he_count / 10.0, 1.0)

        w_v = self._cfg.weight_voltage
        w_e = self._cfg.weight_excitability
        w_h = self._cfg.weight_he_membership
        return w_v * voltage_norm + w_e * excitability + w_h * he_norm

    def _insert_item(self, item: _SurfacedItem) -> None:
        """Insert or update an item in the bounded queue."""
        # If already in queue, update if higher score
        if item.node_id in self._node_ids_in_queue:
            for i, existing in enumerate(self._queue):
                if existing.node_id == item.node_id:
                    if item.score > existing.score:
                        self._queue[i] = item
                        heapq.heapify(self._queue)
                    return

        # If queue at capacity, replace weakest if new item is stronger
        capacity = self._cfg.queue_capacity
        if len(self._queue) >= capacity:
            # heapq[0] is the "smallest" — but our __lt__ inverts, so
            # heapq[0] is actually the highest score.  We want the lowest.
            weakest_idx = max(range(len(self._queue)), key=lambda i: -self._queue[i].score)
            if item.score > self._queue[weakest_idx].score:
                removed = self._queue[weakest_idx]
                self._node_ids_in_queue.discard(removed.node_id)
                self._queue[weakest_idx] = item
                self._node_ids_in_queue.add(item.node_id)
                heapq.heapify(self._queue)
            return

        heapq.heappush(self._queue, item)
        self._node_ids_in_queue.add(item.node_id)

    def _decay_queue(self) -> None:
        """Apply decay to all items in the queue, removing those below threshold.

        Idempotent within a single graph timestep — tracks the last step at
        which decay was applied and skips if already done this step.  This
        allows both ``get_surfaced()`` and ``after_step()`` to call decay
        without double-penalising queue items.
        """
        current_step = getattr(self._graph, 'timestep', -2)
        if current_step == self._last_decay_step:
            return  # Already decayed this step
        self._last_decay_step = current_step

        # Read from substrate config (NeuroGraph's own tunable) with CES config fallback
        graph_config = getattr(self._graph, 'config', {})
        decay_rate = graph_config.get("surfacing_decay_rate", self._cfg.decay_rate)
        min_confidence = graph_config.get("surfacing_min_confidence", self._cfg.min_confidence)

        surviving: List[_SurfacedItem] = []
        for item in self._queue:
            item.score *= decay_rate
            item.age += 1
            if item.score >= min_confidence:
                surviving.append(item)
            else:
                self._node_ids_in_queue.discard(item.node_id)

        self._queue = surviving
        heapq.heapify(self._queue)
