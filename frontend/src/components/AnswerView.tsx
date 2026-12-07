import type { AnswerSource, AskResponse } from '@/types/domain'

/**
 * A cited answer: every sentence carries the sources it was checked against.
 *
 * Sentences that failed the check are listed separately and labelled, never
 * mixed into the answer. Hiding them entirely would make the check look as
 * if it never fires.
 */
export function AnswerView({
  answer,
  onOpenSource,
}: {
  answer: AskResponse
  /** Open a source inside the app; without it, sources link to the publisher. */
  onOpenSource?: (paperId: string) => void
}) {
  const sourceById = new Map(answer.sources.map((source) => [source.number, source]))
  const cited = new Set(answer.claims.flatMap((claim) => claim.citations))
  const shown = answer.sources.filter((source) => cited.has(source.number))

  return (
    <div className="animate-fade-in space-y-3">
      {answer.claims.length > 0 ? (
        <p className="max-w-[70ch] text-base leading-relaxed text-body">
          {answer.claims.map((claim, index) => (
            <span key={index}>
              {claim.text}
              {claim.citations.map((number) => (
                <Citation
                  key={number}
                  source={sourceById.get(number)}
                  number={number}
                  onOpenSource={onOpenSource}
                />
              ))}
              {claim.cautions.length > 0 ? (
                <span
                  title={claim.cautions.map((issue) => issue.detail).join('\n')}
                  className="ms-1 text-2xs font-medium text-caution"
                >
                  check this
                </span>
              ) : null}{' '}
            </span>
          ))}
        </p>
      ) : (
        <p className="text-sm text-muted">{answer.reason}</p>
      )}

      {shown.length > 0 ? (
        <ol className="space-y-1 border-t border-line pt-3 text-xs text-muted">
          {shown.map((source) => (
            <li key={source.number} className="flex gap-2">
              <span className="shrink-0 font-semibold tabular-nums">[{source.number}]</span>
              {onOpenSource ? (
                <button
                  type="button"
                  title={source.passage}
                  onClick={() => onOpenSource(source.paper_id)}
                  className="text-left hover:text-accent-600 hover:underline"
                >
                  {source.title}
                  {source.year ? ` (${source.year})` : ''}
                </button>
              ) : (
                <a
                  href={source.url}
                  title={source.passage}
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-accent-600 hover:underline"
                >
                  {source.title}
                  {source.year ? ` (${source.year})` : ''}
                </a>
              )}
            </li>
          ))}
        </ol>
      ) : null}

      {answer.removed.length > 0 ? (
        <details className="text-xs text-muted">
          <summary className="cursor-pointer text-caution">
            {answer.removed.length === 1
              ? '1 sentence removed by the grounding check'
              : `${answer.removed.length} sentences removed by the grounding check`}
          </summary>
          <ul className="mt-2 space-y-1.5">
            {answer.removed.map((claim, index) => (
              <li key={index}>
                <span className="line-through">{claim.text}</span>
                <span className="block text-faint">{claim.reason}</span>
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  )
}

function Citation({
  number,
  source,
  onOpenSource,
}: {
  number: number
  source: AnswerSource | undefined
  onOpenSource: ((paperId: string) => void) | undefined
}) {
  const className =
    'ms-1 inline-block rounded bg-accent-50 px-1 text-2xs font-semibold text-accent-600 hover:underline'
  if (!source) return null
  return onOpenSource ? (
    <button
      type="button"
      title={source.title}
      aria-label={`Source ${number}: ${source.title}`}
      onClick={() => onOpenSource(source.paper_id)}
      className={className}
    >
      {number}
    </button>
  ) : (
    <a
      href={source.url}
      title={source.title}
      aria-label={`Source ${number}: ${source.title}`}
      target="_blank"
      rel="noreferrer"
      className={className}
    >
      {number}
    </a>
  )
}
