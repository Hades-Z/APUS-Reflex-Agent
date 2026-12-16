import type { SessionId } from '@deepseek-ai/dsh-session/types'

export interface TerminalBenchTraceReceipt {
  readonly traceId: string
  readonly sessionId: SessionId
  readonly datasetVersion: string
  readonly caseId: string
}

export interface TerminalBenchTraceSelection {
  readonly datasetVersion: string
  readonly caseId: string
}

export interface TerminalBenchTraceStatus {
  readonly state: 'waiting' | 'ready' | 'failed'
  readonly executionStatus?: string
  readonly cleanupStatus?: string
}

export type TerminalBenchTraceSubmission =
  | { readonly kind: 'accepted'; readonly receipt: TerminalBenchTraceReceipt }
  | { readonly kind: 'ambiguous'; readonly candidates: readonly TerminalBenchTraceSelection[] }

/** Browser operations for free execution; no evaluation or score contract is exposed. */
export interface TerminalBenchTraceClient {
  submit(query: string, requestId: string, selection?: TerminalBenchTraceSelection): Promise<TerminalBenchTraceSubmission>
  status(traceId: string, signal: AbortSignal): Promise<TerminalBenchTraceStatus>
  cancel(traceId: string): Promise<void>
  open(sessionId: SessionId): void
}
