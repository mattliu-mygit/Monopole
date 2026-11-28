/** The page's names for the types of what the plugin's actions print (api.gen.ts, which ts-rs
 * generates from crates/monopole/src/page_types.rs). */
import type * as Api from './api.gen'

export type SessionEstimates = Api.SessionEstimatesResponse
export type JudgingTokenEstimates = SessionEstimates[string]

export type ScoreSummary = Api.ScoreSummaryResponse
export type ABEntry = Api.ABEntryResponse
export type TrendEntry = Api.TrendEntryResponse
export type AnalysisResponse = Api.AnalysisResponse

export type ReflectionScope = Api.ScopeDescriptorResponse
export type ReflectionTargetSnapshot = Api.TargetSnapshotResponse
export type ReflectionBundleSnapshot = Api.BundleSnapshotResponse
export type EvaluatorRecord = Api.EvaluatorRecordResponse
export type GenerationAttempt = Api.GenerationAttemptResponse
export type ReflectionCandidate = Api.ReflectionCandidateResponse
export type SuccessfulReflectionResult = Api.SuccessfulReflectionResultResponse
export type EmptyReflectionResult = Api.EmptyReflectionResultResponse
export type ReflectionResult = Api.ReflectionResultResponse
export type ReflectionDraft = Api.ReflectionDraftResponse
export type PromotionTargetOutcome = Api.PromotionTargetOutcomeResponse
export type PromotionReceipt = Api.PromotionReceiptResponse
export type ReflectionReviewState = Api.ReflectionReviewResponse
export type ReflectionReviewStatus = ReflectionReviewState['status']

export type DataSelection = Api.DataSelectionResponse
export type ModelDescriptor = Api.ModelDescriptor
export type RubricDescriptor = Api.RubricDescriptor
export type ModelCatalog = Api.ModelCatalogResponse
export type RubricCatalog = Api.RubricCatalog
export type RunConfig = Api.RunConfig
export type EffectiveRunConfig = Api.EffectiveRunConfig

export type ScoringTurnDetail = Api.ScoringTurnDetailResponse
export type ScoringProgress = Api.ScoringProgressResponse
export type ScoringResult = Api.ScoringResultResponse
export type JudgingPlan = Api.JudgingPlanResponse
export type ReviewAttempt = Api.ReviewAttemptResponse
export type InferenceStepAudit = Api.InferenceStepAuditResponse
export type JudgingAttemptSummary = Api.JudgingAttemptSummaryResponse
export type JudgingFailureDetail = Api.JudgingFailureDetailResponse
export type JudgingProgress = Api.JudgingProgressResponse
export type JudgingResult = Api.JudgingProgressResponse
export type ReflectingProgress = Api.ReflectingProgressResponse

export type Run = Api.RunResponse
