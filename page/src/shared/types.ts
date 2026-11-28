/** The page's names for the types of what the plugin's actions print (api.gen.ts). */
import type { components } from './api.gen'

type Schemas = components['schemas']

export type SessionEstimates = Schemas['SessionEstimatesResponse']
export type JudgingTokenEstimates = SessionEstimates[string]

export type ScoreSummary = Schemas['ScoreSummaryResponse']
export type ABEntry = Schemas['ABEntryResponse']
export type TrendEntry = Schemas['TrendEntryResponse']
export type AnalysisResponse = Schemas['AnalysisResponse']

export type ReflectionScope = Schemas['ScopeDescriptorResponse']
export type ReflectionTargetSnapshot = Schemas['TargetSnapshotResponse']
export type ReflectionBundleSnapshot = Schemas['BundleSnapshotResponse']
export type EvaluatorRecord = Schemas['EvaluatorRecordResponse']
export type GenerationAttempt = Schemas['GenerationAttemptResponse']
export type ReflectionCandidate = Schemas['ReflectionCandidateResponse']
export type SuccessfulReflectionResult = Schemas['SuccessfulReflectionResultResponse']
export type EmptyReflectionResult = Schemas['EmptyReflectionResultResponse']
export type ReflectionResult = Schemas['ReflectionResultResponse']
export type ReflectionDraft = Schemas['ReflectionDraftResponse']
export type PromotionTargetOutcome = Schemas['PromotionTargetOutcomeResponse']
export type PromotionReceipt = Schemas['PromotionReceiptResponse']
export type ReflectionReviewState = Schemas['ReflectionReviewResponse']
export type ReflectionReviewStatus = ReflectionReviewState['status']

export type DataSelection = Schemas['DataSelectionResponse']
export type ModelDescriptor = Schemas['ModelDescriptor']
export type RubricDescriptor = Schemas['RubricDescriptor']
export type ModelCatalog = Schemas['ModelCatalogResponse']
export type RubricCatalog = Schemas['RubricCatalog']
export type RunConfig = Schemas['RunConfig']
export type EffectiveRunConfig = Schemas['EffectiveRunConfig']

export type ScoringTurnDetail = Schemas['ScoringTurnDetailResponse']
export type ScoringProgress = Schemas['ScoringProgressResponse']
export type ScoringResult = Schemas['ScoringResultResponse']
export type JudgingPlan = Schemas['JudgingPlanResponse']
export type ReviewAttempt = Schemas['ReviewAttemptResponse']
export type InferenceStepAudit = Schemas['InferenceStepAuditResponse']
export type JudgingAttemptSummary = Schemas['JudgingAttemptSummaryResponse']
export type JudgingFailureDetail = Schemas['JudgingFailureDetailResponse']
export type JudgingProgress = Schemas['JudgingProgressResponse']
export type JudgingResult = Schemas['JudgingProgressResponse']
export type ReflectingProgress = Schemas['ReflectingProgressResponse']

export type Run = Schemas['RunResponse']
