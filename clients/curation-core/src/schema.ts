/*
 * The engine's request and response shapes the curation core uses, from the
 * file `openapi-typescript` generates out of `artifacts/openapi.json`.
 * Nothing here is hand-written.
 */
import type { components } from "./openapi";

type Schemas = components["schemas"];

export type CurationCard = Schemas["CurationCard"];
export type CurationQueueResponse = Schemas["CurationQueueResponse"];
export type QueueReach = Schemas["QueueReach"];
export type ParticleBrief = Schemas["ParticleBrief"];
export type ObserverScopeBrief = Schemas["ObserverScopeBrief"];
export type ConflictBrief = Schemas["ConflictBrief"];
export type DuplicateVerdict = Schemas["DuplicateVerdict"];
export type DuplicateEdge = Schemas["DuplicateEdge"];
export type DuplicateGroupGestureRequest = Schemas["DuplicateGroupGestureRequest"];
export type CurationGestureResponse = Schemas["CurationGestureResponse"];
export type AbstractionGestureRequest = Schemas["AbstractionGestureRequest"];
export type UnexaminedGestureRequest = Schemas["UnexaminedGestureRequest"];
export type UnexaminedGestureResponse = Schemas["UnexaminedGestureResponse"];
export type UnexaminedRetireLine = Schemas["UnexaminedRetireLine"];
export type StrandedRegionGestureRequest = Schemas["StrandedRegionGestureRequest"];
export type StrandedRegionBrief = Schemas["StrandedRegionBrief"];
export type StitchCandidate = Schemas["StitchCandidate"];
export type ResolutionAction = Schemas["ResolutionAction"];
export type ReviewRequest = Schemas["ReviewRequest"];
export type LinkRequest = Schemas["LinkRequest"];
export type ParticleRelation = Schemas["ParticleRelation"];
export type DepositTextRequest = Schemas["DepositTextRequest"];
export type DepositUrlRequest = Schemas["DepositUrlRequest"];
export type DepositResponse = Schemas["DepositResponse"];
export type AgentWriteResult = Schemas["AgentWriteResult"];
export type CorpusRetractRequest = Schemas["CorpusRetractRequest"];
export type CorpusRetractResponse = Schemas["CorpusRetractResponse"];
export type OperatorSupersedeRequest = Schemas["OperatorSupersedeRequest"];
export type OperatorRetractRequest = Schemas["OperatorRetractRequest"];
export type ParticleRetractEndpointResponse = Schemas["ParticleRetractEndpointResponse"];
export type RetirementRestoreRequest = Schemas["RetirementRestoreRequest"];
export type RetirementRestoreResponse = Schemas["RetirementRestoreResponse"];
export type DemotionBrief = Schemas["DemotionBrief"];
export type ParticleSubjectAssignRequest = Schemas["ParticleSubjectAssignRequest"];
export type SubjectChangeRequest = Schemas["SubjectChangeRequest"];
export type SubjectUndoRequest = Schemas["SubjectUndoRequest"];
export type SubjectChangeResult = Schemas["SubjectChangeResult"];
export type Subject = Schemas["Subject"];
export type SubjectSuggestionItem = Schemas["SubjectSuggestionItem"];
export type CurationAffirmRequest = Schemas["CurationAffirmRequest"];
export type CurationSnoozeRequest = Schemas["CurationSnoozeRequest"];
export type CurationEventResponse = Schemas["CurationEventResponse"];
export type ReindexRequest = Schemas["ReindexRequest"];
export type ReindexResponse = Schemas["ReindexResponse"];
export type SuggestedSubject = Schemas["SuggestedSubject"];
export type SubjectAcceptRequest = Schemas["SubjectAcceptRequest"];
export type SubjectAcceptResult = Schemas["SubjectAcceptResult"];
export type CorpusLinksDismissRequest = Schemas["CorpusLinksDismissRequest"];
export type CorpusLinksDismissResponse = Schemas["CorpusLinksDismissResponse"];
export type HealthResponse = Schemas["HealthResponse"];
