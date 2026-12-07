import { useEffect, useRef, useState } from 'react'

import { research } from '@/lib/api'
import type { ResearchEvent } from '@/types/domain'

import { AnswerView } from './AnswerView'
import { QuestionForm } from './QuestionForm'
import { Spinner } from './primitives'

/**
 * The research assistant, showing its work.
 *
 * The model picks the searches, so which ones it picked and why is part of
 * the result: a reader needs it to judge what the answer could have missed.
 */
export function ResearchPanel() {
  const [busy, setBusy] = useState(false)
  const [events, setEvents] = useState<ResearchEvent[]>([])
  const [error, setError] = useState<string | null>(null)
  const inFlight = useRef<AbortController | null>(null)

  useEffect(() => () => inFlight.current?.abort(), [])

  async function handleResearch(question: string) {
    const controller = new AbortController()
    inFlight.current = controller
    setBusy(true)
    setError(null)
    setEvents([])
    try {
      await research(
        question,
        (event) => setEvents((current) => [...current, event]),
        controller.signal,
      )
    } catch (caught: unknown) {
      if (controller.signal.aborted) return
      setError(caught instanceof Error ? caught.message : 'The research run failed.')
    }
    setBusy(false)
  }

  const answer = events.find((event) => event.type === 'done')?.answer ?? null
  const failure = events.find((event) => event.type === 'error')?.message ?? error
  const searches = events.filter((event) => event.type === 'searching')
  const found = events.filter((event) => event.type === 'found')
  const latest = events.at(-1)

  return (
    <section className="space-y-4">
      <div className="surface-panel space-y-3 p-4">
        <div>
          <h2 className="text-sm font-semibold text-strong">Research assistant</h2>
          <p className="mt-1 text-sm text-muted">
            Ask a question. The assistant chooses its own searches, up to three, then writes a
            cited answer.
          </p>
        </div>
        <QuestionForm
          label="Research question"
          placeholder="Does the gut microbiome influence depression?"
          action="Research"
          busy={busy}
          onAsk={(question) => void handleResearch(question)}
        />
      </div>

      <div aria-live="polite" className="space-y-4">
        {searches.length > 0 || busy ? (
          <ol className="surface-panel space-y-2.5 p-4 text-sm">
            {searches.map((step, index) => (
              <li key={index} className="flex gap-3">
                <span className="shrink-0 font-semibold tabular-nums text-faint">{index + 1}</span>
                <span className="min-w-0">
                  <span className="font-medium text-strong">“{step.query}”</span>
                  {found[index] ? (
                    <span className="ms-2 text-xs text-muted">{found[index].message}</span>
                  ) : null}
                  <span className="block text-xs text-muted">{step.message}</span>
                </span>
              </li>
            ))}
            {busy ? (
              <li className="flex items-center gap-2 text-muted">
                <Spinner className="h-3.5 w-3.5" />
                {latest?.type === 'searching'
                  ? 'Searching PubMed, arXiv and Crossref'
                  : latest?.type === 'answering'
                    ? latest.message
                    : 'Deciding what to do next'}
              </li>
            ) : null}
          </ol>
        ) : null}

        {failure ? <p className="text-sm text-critical">{failure}</p> : null}
        {answer ? (
          <div className="surface-panel p-4">
            <AnswerView answer={answer} />
          </div>
        ) : null}
      </div>
    </section>
  )
}
