// Generated from crates/monopole/src/page_types.rs by ts-rs; don't edit. Regenerate with
// `npm run generate:types`.

export type ABEntryResponse = { config_version: string, evaluated_target_count: number, scores: { [key in string]: MeanCountResponse }, };

export type AnalysisResponse = { ab_leaderboard: Array<ABEntryResponse>, coaching_markdown: string, summary: Array<ScoreSummaryResponse>, trends: Array<TrendEntryResponse>, };

export type ArmResult = { arm: "baseline" | "candidate", artifact_changes: Array<ArtifactChange>, artifact_digests: { [key in string]: string }, duration_seconds: number, exit_code: number | null, final_workspace_digest: string | null, infrastructure_error?: string | null, initial_workspace_digest: string, session_transcript?: string | null, status: "exited" | "timed_out" | "infrastructure_failed", transcript: string, transcript_digest: string, };

export type ArtifactChange = { action: "added" | "modified" | "deleted", after_digest: string | null, before_digest: string | null, diff: string, path: string, };

export type AuthoredTask = { author_backend: string, author_model: string, goal: string, judging_criteria: Array<string>, materials: Array<TaskMaterial>, prompt: string, required_executables: Array<string>, required_files: Array<string>, requires_git_metadata: boolean, schema_version: "3", setup_mode: "prepared_workspace" | "agent_bootstrap", start_checks: Array<string>, task_id: string, workspace_digest: string, };

export type BehavioralFeedbackResponse = { desired_behavior: string | null, problem: string | null, success: string | null, };

export type BundleSnapshotResponse = { revision: string, scope: ScopeDescriptorResponse | null, targets: Array<TargetSnapshotResponse>, };

export type ChallengeCesRecord = { baseline_case_id: string, candidate_case_id: string, comparison_id: string, verdict_score_id: string, };

export type ChallengeResult = { baseline: ArmResult | null, candidate: ArmResult | null, candidate_id: string, ces_record?: ChallengeCesRecord | null, ces_error?: string | null, challenge_id: string, execution: ExecutionIdentity, judges: Array<JudgeVerdict>, reason: string | null, schema_version: "1", status: "complete" | "incomplete" | "invalid_task", task: AuthoredTask | null, winner: "baseline" | "candidate" | "tie", };

export type DataSelectionResponse = { session_ids: Array<string>, since: string | null, timezone: string | null, until: string | null, };

export type EffectiveModelSelection = { challenge_judges: Array<PositionedJudge>, judges: Array<PositionedJudge>, proposal_evaluator: ModelDescriptor, proposal_writer: ModelDescriptor, };

export type EffectiveRunConfig = { candidate_budget: number, force: boolean, judging_context: JudgingContextPolicy, model_catalog_version: string, models: EffectiveModelSelection, pipeline_version: string, rubric_catalog_version: string, rubrics: Array<RubricDescriptor>, schema_version: "5", selection_warnings: Array<SelectionWarning>, };

export type EmptyReflectionResultResponse = { candidates: Array<ReflectionCandidateResponse>, reason: string, };

export type EvaluatorRecordResponse = { evaluation_id: string, rationale: string, requested_backend: string, requested_family: string, requested_model: string, resolved_backend: string, resolved_family: string, resolved_model: string, score: number, target_revision: string, usage: { [key in string]: number }, };

export type ExecutionIdentity = { command: Array<string>, effort: string | null, environment: Array<NamedDigest>, execution_id: string, harness: "codex" | "claude", harness_version: string, image: string, image_digest: string, model: string, model_family: string, network_enabled: boolean, runtime_files: Array<NamedDigest>, schema_version: "1", timeout_seconds: number, workspace_digest: string, };

export type GenerationAttemptResponse = { attempt_id: string, candidate_revision: string | null, changed_paths: Array<string>, error: string | null, error_type: string | null, number: number, requested_writer: ModelDescriptor, resolved_backend: string | null, resolved_family: string | null, resolved_model: string | null, response_digest: string | null, response_excerpt: string | null, status: "succeeded" | "failed" | "cancelled", usage: { [key in string]: number }, };

export type InferenceResponseDiagnosticResponse = { completion_details?: { [key in string]: number }, content_characters: number, finish_reason?: string | null, usage?: { [key in string]: number }, };

export type InferenceStepAuditResponse = { artifact_id: string, output_mode?: string | null, phase: "digest" | "window" | "merge", raw_output_digest?: string | null, requested_model: string, resolved_model?: string | null, response_diagnostics?: Array<InferenceResponseDiagnosticResponse>, reused: boolean, schema_fallback_reason?: string | null, schema_name: string, transport_request_count: number, usage: { [key in string]: number }, };

export type JudgeVerdict = { backend: string, baseline_label: string, candidate_label: string, family: string, position: number, rationale: string, requested_model: string, resolved_model: string, rubrics: Array<RubricVerdict>, task_invalid_reason?: string | null, task_valid: boolean, usage: { [key in string]: number }, winner: "baseline" | "candidate" | "tie", };

export type JudgingActivityEventResponse = { artifact_id?: string | null, at: string, completion_tokens?: number | null, conversation_id?: string | null, elapsed_seconds?: number | null, error_category?: string | null, estimated_input_tokens?: number | null, exit_code?: number | null, finish_reason?: string | null, id: number, item_index?: number | null, item_total?: number | null, max_attempts?: number | null, max_output_tokens?: number | null, message: string, model?: string | null, model_context_tokens?: number | null, output_mode?: string | null, output_sha256?: string | null, phase: string, prompt_characters?: number | null, provider_error_code?: string | null, provider_error_message?: string | null, provider_status?: number | null, reasoning_tokens?: number | null, request_attempt?: number | null, retry_reason?: string | null, rubric?: string | null, status?: string | null, stderr_chars?: number | null, stdout_chars?: number | null, };

export type JudgingAttemptSummaryResponse = { attempt_count: number, attempts: Array<ReviewAttemptResponse>, conversation_id: string, rating: number | null, review_status: "complete" | "degraded" | "not_evaluable" | "failed", rubric: string, scope: "session", successful_reviewer_count: number | null, };

export type JudgingContextPolicy = { contract_version: "4", digest_max_tokens: number, finding_max_tokens: number, large_model_threshold_tokens: 200000, max_chunks: number, overlap_turns: 1, };

export type JudgingFailureDetailResponse = { attempt_count: number, attempts: Array<ReviewAttemptResponse>, conversation_id: string, error_type: string, message: string | null, rubric: string, scope: "session", };

export type JudgingPlanResponse = { cohort_id: string, input_policy: JudgingContextPolicy, panel_size: number, plan_id: string, protocol: { [key in string]: unknown }, requested_rubrics: Array<RubricDescriptor>, schema_version: string, sessions: Array<JudgingPlanSessionResponse>, totals: JudgingPlanTotalsResponse, };

export type JudgingPlanRubricResponse = { content_digest: string, evaluation_unit: "session", id: string, label: string, maximum_reviewer_attempts: number, minimum_reviewer_attempts: number, pass_threshold: number, version: string, };

export type JudgingPlanSessionResponse = { conversation_id: string, raw_coverage_trace_ids: Array<string>, reviewers: Array<JudgingReviewerPlanResponse>, rubrics: Array<JudgingPlanRubricResponse>, turn_count: number, };

export type JudgingPlanTotalsResponse = { maximum_digest_calls: number, maximum_merge_calls: number, maximum_reviewer_attempts: number, maximum_window_calls: number, minimum_reviewer_attempts: number, planned_rubrics: number, sessions_planned: number, turns_considered: number, windows_planned: number, };

export type JudgingProgressResponse = { attempt_summaries: Array<JudgingAttemptSummaryResponse>, attempt_summaries_truncated: boolean, attempt_summary_count: number, coverage_complete: boolean, digest_steps_completed: number, events: Array<JudgingActivityEventResponse>, failure_count: number, failure_detail_count: number, failure_details: Array<JudgingFailureDetailResponse>, failure_details_truncated: boolean, maximum_digest_steps: number, maximum_merge_steps: number, maximum_reviewer_attempts: number, maximum_window_steps: number, merge_steps_completed: number, minimum_reviewer_attempts: number, not_evaluable_rubrics: number, phase: string, plan_id: string, planned_rubrics: number, rated_rubrics: number, reviewer_attempts_completed: number, rubrics_completed: number, scores_written: number, started_at: string, status_message: string, window_steps_completed: number, write_failure_count: number, };

export type JudgingRawTurnResponse = { estimated_tokens: number, position: number, raw_digest: string, trace_id: string, };

export type JudgingReviewerPlanResponse = { judge: PositionedJudge, ordinal: number, skip_reason: "insufficient_context_capacity" | null, status: "planned" | "skipped", window_plan: JudgingWindowPlanResponse | null, work_bounds: JudgingWorkBoundsResponse, };

export type JudgingTokenEstimateResponse = { largest_turn_tokens: number, total_tokens: number, turn_tokens: Array<number>, };

export type JudgingWindowPlanResponse = { capacity_reserve_tokens: number, chunk_count: number, contract_version: "3", conversation_id: string, input_cap_tokens: number, merge_input_tokens: number, overlap_turns: number, plan_id: string, raw_budget_tokens: number, raw_coverage_trace_ids: Array<string>, raw_turns: Array<JudgingRawTurnResponse>, target_raw_tokens: number, token_counter: "utf8_bytes_div_3" | "o200k_base" | "o200k_harmony", windows: Array<JudgingWindowResponse>, };

export type JudgingWindowResponse = { core_trace_ids: Array<string>, index: number, raw_tokens: number, raw_trace_ids: Array<string>, raw_turn_digests: Array<string>, window_id: string, };

export type JudgingWorkBoundsResponse = { digest_calls: number, merge_calls_per_rubric: number, window_calls_per_rubric: number, };

export type MeanCountResponse = { count: number, mean: number, };

export type ModelCatalogResponse = { available_models: Array<ModelDescriptor>, catalog_version: string, judging_context: JudgingContextPolicy, proposal_evaluator_preferences: Array<string>, recommended_challenge_judges: Array<string>, recommended_judges: Array<string>, recommended_proposal_model: string | null, };

export type ModelDescriptor = { family: string, id: string, label: string, max_input_tokens: number, merge_budget_tokens: number, provider: string, provider_model: string, question_budget_tokens: number, supported_roles: Array<"proposal_writer" | "judge" | "proposal_evaluator">, token_counter: "utf8_bytes_div_3" | "o200k_base" | "o200k_harmony", whole_budget_tokens: number | null, window_budget_tokens: number | null, };

export type NamedDigest = { digest: string, name: string, };

export type PositionedJudge = { family: string, id: string, label: string, max_input_tokens: number, merge_budget_tokens: number, position: number, provider: string, provider_model: string, question_budget_tokens: number, role: "judge", supported_roles: Array<"proposal_writer" | "judge" | "proposal_evaluator">, token_counter: "utf8_bytes_div_3" | "o200k_base" | "o200k_harmony", whole_budget_tokens: number | null, window_budget_tokens: number | null, };

export type PromotionReceiptResponse = { candidate_id: string, challenge_id: string | null, challenge_reason: string | null, challenge_status: string | null, decided_at: string, evaluated_candidate: BundleSnapshotResponse, outcomes: Array<PromotionTargetOutcomeResponse>, past: BundleSnapshotResponse, promoted: BundleSnapshotResponse, promoted_was_evaluated: boolean, promotion_id: string, review_revision: number, run_id: string, sandbox_verified: boolean, unevaluated_d_acknowledged: boolean, unverified_b_acknowledged: boolean, };

export type PromotionTargetOutcomeResponse = { action: "create" | "update", locator: string, message: string | null, reason: "source_drift" | "write_failed" | null, status: "applied" | "not_applied", };

export type ReflectingProgressResponse = { attempted: number, events: Array<ReflectionActivityEventResponse>, no_improvement_patience: number, phase: string, proposal_evaluator: string, proposal_writer: string, rejected: number, scored: number, started_at: string, status_message: string, total_attempts: number, valid: number, };

export type ReflectionActivityEventResponse = { acting_role?: string | null, at: string, attempt_id?: string | null, candidate?: number | null, changed_paths?: Array<string> | null, error?: string | null, error_type?: string | null, evaluation_id?: string | null, id: number, message: string, model?: string | null, phase: string, response_digest?: string | null, response_excerpt?: string | null, score?: number | null, status?: string | null, };

export type ReflectionCandidateResponse = { bundle: BundleSnapshotResponse, candidate_id: string, evaluation: EvaluatorRecordResponse, generation_attempt_id: string, rationale: string, requested_writer: ModelDescriptor, resolved_writer_backend: string, resolved_writer_family: string, resolved_writer_model: string, score: number, score_delta: number, };

export type ReflectionDraftResponse = { bundle: BundleSnapshotResponse, candidate_id: string, revision: string, };

export type ReflectionResultResponse = SuccessfulReflectionResultResponse | EmptyReflectionResultResponse;

export type ReflectionReviewResponse = { changed_targets?: Array<string> | null, current?: BundleSnapshotResponse | null, dismissed_at?: string | null, draft: ReflectionDraftResponse | null, receipt?: PromotionReceiptResponse | null, selected_candidate_id: string, stale?: boolean | null, stale_reason?: string | null, status: "pending" | "promoted" | "partial" | "dismissed", };

export type ReviewAttemptResponse = { behavioral_feedback: BehavioralFeedbackResponse | null, error_type: string | null, evidence_ids: Array<string>, message: string | null, output_mode: string | null, position: number, rationale: string | null, raw_output_digest: string | null, requested_backend: string, requested_family: string, requested_model: string, resolved_family: string | null, resolved_model: string | null, role: string, schema_fallback_reason: string | null, schema_name: string | null, score: number | null, skip_reason?: "insufficient_context_capacity" | null, status: "succeeded" | "abstained" | "failed" | "skipped", steps: Array<InferenceStepAuditResponse>, transport_request_count: number, trigger: string, usage: { [key in string]: unknown }, verdict_schema_version: number | null, };

export type RubricCatalog = { catalog_version: string, rubrics: Array<RubricDescriptor>, };

export type RubricDescriptor = { content_digest: string, evaluation_unit: "session", id: string, label: string, pass_threshold: number, version: string, };

export type RubricVerdict = { baseline_score: number, candidate_score: number, delta?: number | null, rationale: string, rubric_id: string, winner: "baseline" | "candidate" | "tie", };

export type RunConfig = { candidate_budget: number, challenge_judge_models: Array<string>, force: boolean, judge_models: Array<string>, model_catalog_version: string, proposal_evaluator_model: string, proposal_model: string, rubric_catalog_version: string, rubrics: Array<string>, };

export type RunResponse = { auto_run: boolean, created_at: string, current_stage_succeeded: boolean, data_selection: DataSelectionResponse | null, effective_config: EffectiveRunConfig | null, error: string | null, judging_plan: JudgingPlanResponse | null, judging_progress: JudgingProgressResponse | null, judging_result: JudgingProgressResponse | null, reflecting_progress: ReflectingProgressResponse | null, reflecting_result: ReflectionResultResponse | null, reflection_review: ReflectionReviewResponse | null, reflection_review_revision: number, run_config: RunConfig | null, run_id: string, scoring_progress: ScoringProgressResponse | null, scoring_result: ScoringResultResponse | null, status: "created" | "scoring" | "judging" | "reflecting" | "complete" | "failed" | "cancelled", turn_cohort: { [key in string]: unknown } | null, };

export type ScopeDescriptorResponse = { kind: string, patterns: Array<string>, target_id: string, };

export type ScoreSummaryResponse = { binary: boolean, ci: [number, number], confident: boolean, count: number, mean: number, pass_rate: number | null, scorer: string, tag_counts: { [key in string]: number }, };

export type ScoringProgressResponse = { scored: number, status_message: string, total: number, turn_details: Array<ScoringTurnDetailResponse>, written: number, };

export type ScoringResultResponse = { errors: number, scores_written: number, sessions_scored: number, status_message?: string | null, turn_details: Array<ScoringTurnDetailResponse>, turns_scored: number, };

export type ScoringTurnDetailResponse = { conversation_id: string, denials: number, errors: number, model: string | null, scores: { [key in string]: number }, steering: number, tokens: number, tool_count: number, tools_used: Array<string>, trace_id: string, user_input: string, };

export type SelectionWarning = { affected_roles: Array<string>, code: string, compared_families: Array<string>, message: string, selected_model_ids: Array<string>, };

export type SessionEstimatesResponse = { [key in string]: { [key in string]: JudgingTokenEstimateResponse } };

export type SuccessfulReflectionResultResponse = { baseline: BundleSnapshotResponse, baseline_evaluation: EvaluatorRecordResponse, baseline_score: number, baseline_won: boolean, candidates: Array<ReflectionCandidateResponse>, challenge: ChallengeResult | null, generation_attempts: Array<GenerationAttemptResponse>, provisional_candidate_id: string | null, reason: string | null, recommended_candidate_id: string | null, score_basis: "predicted_evaluator", };

export type TargetSnapshotResponse = { content: string | null, display_name: string, exists: boolean, kind: string, locator: string, path: string | null, revision: string, };

export type TaskMaterial = { destination: string, kind: "git_repository", revision: string, url: string, };

export type TrendEntryResponse = { delta: number, direction: "regression" | "improvement", older_mean: number, recent_mean: number, sample_count: number, scorer: string, significant: boolean, };
