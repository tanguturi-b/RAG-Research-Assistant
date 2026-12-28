import { useMemo, useRef, useState } from 'react'
import { usePaperComparison } from '../hooks/usePaperComparison.js'
import { annotateDocuments } from '../utils/documentFormatters.js'
import { CloseIcon, CompareIcon, DocumentIcon } from './Icons.jsx'
import UploadDropzone from './UploadDropzone.jsx'
import '../styles/paper-comparison.css'

const PROFILE_FIELDS = [
  ['research_problem', 'Research Problem & Objectives'],
  ['methodology', 'Proposed Methodology'],
  ['algorithms_techniques', 'Algorithms & Techniques'],
  ['datasets', 'Datasets Used'],
  ['experimental_setup', 'Experimental Setup'],
  ['results_findings', 'Results & Findings'],
  ['limitations', 'Limitations'],
  ['future_work', 'Future Work'],
]

const SECTION_TABS = [
  { id: 'all', label: 'All Sections' },
  { id: 'papers', label: 'Individual Findings' },
  { id: 'table', label: 'Comparison Table' },
  { id: 'synthesis', label: 'Similarities & Differences' },
  { id: 'conflicts_gaps', label: 'Conflicts & Gaps' },
  { id: 'objective', label: 'Objective Fit' },
]

function CitationPills({ citations = [], docMap, onOpenPage }) {
  if (!Array.isArray(citations) || citations.length === 0) return null

  return (
    <div className="pc-citations">
      {citations.map((cite, idx) => {
        const doc = docMap.get(cite.document_id)
        const hasVerifiedPage =
          cite.page_verified !== false &&
          typeof cite.page_number === 'number' &&
          cite.page_number > 0
        if (!hasVerifiedPage) {
          return (
            <span
              key={`${cite.source_id}-${idx}`}
              className="pc-cite-btn is-unverified"
              title={`${cite.document_name} — page number unavailable (${cite.source_id})`}
            >
              {cite.paper_label || cite.source_id} &middot; page unavailable
            </span>
          )
        }
        const title = `${cite.document_name} — Page ${cite.page_number} (${cite.source_id})`
        return (
          <button
            key={`${cite.source_id}-${idx}`}
            type="button"
            className="pc-cite-btn"
            title={title}
            onClick={() => {
              if (doc && typeof onOpenPage === 'function') {
                onOpenPage(doc, cite.page_number)
              }
            }}
          >
            {cite.paper_label || cite.source_id} &middot; p.{cite.page_number}
          </button>
        )
      })}
    </div>
  )
}

function fieldTextClass(field) {
  if (field?.status === 'extraction_failed') return 'pc-field-text is-failed'
  return `pc-field-text${field?.found ? '' : ' is-missing'}`
}

function PaperComparisonPanel({
  documents = [],
  uploading = false,
  uploadProgress = 0,
  uploadPhase = null,
  uploadError = null,
  onUpload,
  onPreviewDocument,
}) {
  const fileInputRef = useRef(null)
  const [filterText, setFilterText] = useState('')
  const [activeSection, setActiveSection] = useState('all')

  const {
    minPapers,
    maxPapers,
    ollamaModel,
    configError,
    selectedIds,
    researchObjective,
    setResearchObjective,
    selectionError,
    setSelectionError,
    comparing,
    compareError,
    result,
    togglePaper,
    addPaperId,
    findSelectedContentDuplicate,
    removePaper,
    clearSelection,
    runComparison,
    cancelComparison,
  } = usePaperComparison({ documents })

  const annotatedDocuments = useMemo(
    () => annotateDocuments(documents),
    [documents],
  )

  const docMap = useMemo(() => {
    const map = new Map()
    for (const doc of annotatedDocuments) {
      map.set(doc.id, doc)
    }
    return map
  }, [annotatedDocuments])

  const filteredDocuments = useMemo(() => {
    const needle = filterText.trim().toLowerCase()
    if (!needle) return annotatedDocuments
    return annotatedDocuments.filter((doc) =>
      String(doc.filename || '').toLowerCase().includes(needle),
    )
  }, [annotatedDocuments, filterText])

  const selectedDocs = useMemo(
    () => selectedIds.map((id) => docMap.get(id)).filter(Boolean),
    [selectedIds, docMap],
  )

  async function handleUploadForComparison(file) {
    if (typeof onUpload !== 'function') return
    // Always let the backend check SHA-256 content hash (never match by filename only).
    const response = await onUpload(file)
    if (!response || !response.document_id) return

    if (response.duplicate) {
      const added = addPaperId(response.document_id, {
        contentHash: response.content_hash,
        filename: response.filename,
      })
      if (added) {
        setSelectionError(
          `Identical PDF already in Knowledge Base as "${response.filename}" — selected without creating a duplicate.`,
        )
      }
      return
    }

    addPaperId(response.document_id, {
      contentHash: response.content_hash,
      filename: response.filename,
    })
  }

  const count = selectedIds.length
  const isReady = count >= minPapers && count <= maxPapers
  const countPillClass = `pc-count-pill${
    count === maxPapers ? ' is-full' : isReady ? ' is-ready' : ''
  }`

  const showSection = (id) => activeSection === 'all' || activeSection === id
  const hasObjectiveAssessment = Boolean(result?.synthesis?.objective_assessment)

  return (
    <section
      className="pc-panel panel-scroll"
      aria-label="Research Paper Comparison"
    >
      <div className="pc-content">
        <header className="pc-header">
          <div>
            <h1 className="pc-heading">Research Paper Comparison</h1>
            <p className="pc-subtitle">
              Select {minPapers} to {maxPapers} indexed research papers to compare
              methodologies, datasets, findings, limitations, conflicts, and research
              gaps with page-level evidence.
            </p>
          </div>
          <div className="pc-header-meta">
            <span className={countPillClass} aria-live="polite">
              <CompareIcon size={14} />
              <span>
                {count} / {maxPapers} selected
              </span>
            </span>
          </div>
        </header>

        {configError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{configError}</span>
          </div>
        ) : null}

        {selectionError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{selectionError}</span>
            <button
              type="button"
              className="kb-banner-dismiss"
              aria-label="Dismiss message"
              onClick={() => setSelectionError(null)}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        {uploadError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{uploadError}</span>
          </div>
        ) : null}

        {/* Paper Selection Area */}
        <div className="pc-setup-grid">
          <div className="pc-card">
            <div className="pc-card-header">
              <div>
                <h2 className="pc-card-title">Select from Knowledge Base</h2>
                <p className="pc-card-hint">
                  Only indexed papers can be compared. Duplicates are prevented.
                </p>
              </div>
              <span className="pc-doc-meta">{documents.length} total</span>
            </div>

            <input
              type="search"
              className="pc-search-input"
              placeholder="Filter papers by filename..."
              aria-label="Filter Knowledge Base papers"
              value={filterText}
              onChange={(event) => setFilterText(event.target.value)}
            />

            {filteredDocuments.length === 0 ? (
              <div className="pc-empty-tray">
                {documents.length === 0
                  ? 'No PDFs in your Knowledge Base yet. Upload research papers on the right.'
                  : 'No documents match your filter.'}
              </div>
            ) : (
              <div className="pc-doc-picker-list panel-scroll" role="listbox" aria-multiselectable="true">
                {filteredDocuments.map((doc) => {
                  const isSelected = selectedIds.includes(doc.id)
                  const isCompleted = doc.rawStatus === 'completed'
                  const dupMatch = !isSelected
                    ? findSelectedContentDuplicate(doc)
                    : null
                  const disableAdd =
                    !isCompleted ||
                    Boolean(dupMatch) ||
                    (!isSelected && count >= maxPapers)
                  return (
                    <button
                      key={doc.id}
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      className={`pc-doc-row${isSelected ? ' is-selected' : ''}${
                        dupMatch ? ' is-duplicate-locked' : ''
                      }`}
                      disabled={disableAdd && !isSelected}
                      onClick={() => togglePaper(doc)}
                      title={
                        dupMatch
                          ? `Identical PDF content to ${dupMatch.label} (${dupMatch.doc.filename})`
                          : !isCompleted
                            ? `${doc.filename} is ${doc.status.toLowerCase()} and cannot be compared yet.`
                            : doc.contentHash
                              ? `${doc.filename} (SHA-256: ${doc.contentHash.slice(0, 12)}...)`
                              : doc.filename
                      }
                    >
                      <span className="pc-doc-check" aria-hidden="true">
                        {isSelected ? '✓' : ''}
                      </span>
                      <span className="pc-doc-info">
                        <span className="pc-doc-name">{doc.filename}</span>
                        <span className="pc-doc-meta">
                          {doc.pages} {doc.pages === 1 ? 'page' : 'pages'} &middot;{' '}
                          {doc.chunks} {doc.chunks === 1 ? 'chunk' : 'chunks'}
                          {doc.displayDiscriminator
                            ? ` · ${doc.displayDiscriminator}`
                            : ''}
                        </span>
                      </span>
                      {dupMatch ? (
                        <span className="pc-status-badge is-duplicate">
                          Same as {dupMatch.label}
                        </span>
                      ) : doc.isContentDuplicate ? (
                        <span className="pc-status-badge is-duplicate">
                          Duplicate
                        </span>
                      ) : (
                        <span className={`pc-status-badge is-${doc.rawStatus}`}>
                          {doc.status}
                        </span>
                      )}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          <div className="pc-card">
            <div className="pc-card-header">
              <div>
                <h2 className="pc-card-title">Selected Papers ({count}/{maxPapers})</h2>
                <p className="pc-card-hint">
                  Upload a new PDF or pick from the Knowledge Base.
                </p>
              </div>
              {count > 0 ? (
                <button
                  type="button"
                  className="pc-text-btn"
                  onClick={clearSelection}
                >
                  Clear all
                </button>
              ) : null}
            </div>

            {selectedDocs.length === 0 ? (
              <div className="pc-empty-tray">
                Select between {minPapers} and {maxPapers} indexed papers to begin.
              </div>
            ) : (
              <div className="pc-selected-list">
                {selectedDocs.map((doc, idx) => (
                  <div key={doc.id} className="pc-selected-item">
                    <span className="pc-paper-label">P{idx + 1}</span>
                    <span className="pc-selected-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="pc-selected-pages">{doc.pages}p</span>
                    <button
                      type="button"
                      className="pc-remove-btn"
                      aria-label={`Remove ${doc.filename}`}
                      onClick={() => removePaper(doc.id)}
                    >
                      <CloseIcon size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <UploadDropzone
              fileInputRef={fileInputRef}
              uploading={uploading}
              uploadProgress={uploadProgress}
              uploadPhase={uploadPhase}
              onFileSelect={handleUploadForComparison}
            />
          </div>
        </div>

        {/* Research Objective & Action */}
        <div className="pc-card">
          <label htmlFor="pc-objective-field" className="pc-objective-label">
            Research Topic or Objective{' '}
            <span className="pc-card-hint">(Optional)</span>
          </label>
          <textarea
            id="pc-objective-field"
            className="pc-objective-input"
            placeholder="Example: Building a low-memory RAG assistant for undergraduate PDF research papers without hallucinations..."
            value={researchObjective}
            maxLength={1000}
            onChange={(event) => setResearchObjective(event.target.value)}
            disabled={comparing}
          />
          <div className="pc-action-row">
            <span className="pc-card-hint">
              Runs locally using existing embeddings &amp; Ollama
              {ollamaModel ? ` (${ollamaModel})` : ''}. No papers are universally
              ranked better without context.
            </span>
            <div className="pc-action-buttons">
              {comparing ? (
                <button
                  type="button"
                  className="pc-secondary-btn"
                  onClick={cancelComparison}
                >
                  Cancel
                </button>
              ) : null}
              <button
                type="button"
                className="pc-primary-btn"
                disabled={!isReady || comparing || uploading}
                onClick={runComparison}
              >
                <CompareIcon size={15} />
                <span>{comparing ? 'Comparing Papers...' : 'Compare Papers'}</span>
              </button>
            </div>
          </div>
        </div>

        {compareError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{compareError}</span>
          </div>
        ) : null}

        {comparing ? (
          <div className="pc-processing-card" role="status" aria-live="polite">
            <span className="pc-spinner" aria-hidden="true" />
            <div>
              <p className="pc-processing-title">
                Analyzing {count} research papers locally...
              </p>
              <p className="pc-processing-sub">
                Retrieving grounded page passages, extracting per-paper profiles, and
                synthesizing similarities, differences, conflicts, and gaps.
              </p>
            </div>
          </div>
        ) : null}

        {/* Structured Comparison Results */}
        {result && !comparing ? (
          <div className="pc-results">
            <div className="pc-legend">
              <div className="pc-legend-badges">
                <span className="pc-type-badge is-fact">Extracted fact</span>
                <span>Grounded directly in cited PDF passages</span>
                <span className="pc-type-badge is-interpretation">
                  AI interpretation
                </span>
                <span>Synthesized across papers &amp; objective</span>
              </div>
              <span>
                {result.comparison_config?.selected_count} papers &middot;{' '}
                {Math.round((result.timings_ms?.total_ms || 0) / 100) / 10}s
              </span>
            </div>

            {Array.isArray(result.warnings) && result.warnings.length > 0 ? (
              <div className="pc-warning-box" role="status">
                <strong>Analysis Notes</strong>
                {result.warnings.map((warning, idx) => (
                  <span key={idx}>• {warning}</span>
                ))}
              </div>
            ) : null}

            {result.synthesis_status === 'failed' ? (
              <div className="kb-banner is-error" role="alert">
                <span className="kb-banner-content">
                  Cross-paper synthesis could not be parsed cleanly from the local
                  model. Individual paper findings and verified source passages are
                  shown below.
                </span>
              </div>
            ) : result.synthesis_status === 'partial' ? (
              <div className="pc-warning-box" role="status">
                <strong>Partial Synthesis</strong>
                <span>
                  Part of the synthesis output was incomplete. Verified findings
                  remain available below.
                </span>
              </div>
            ) : null}

            <div className="pc-section-tabs" role="tablist" aria-label="Comparison sections">
              {SECTION_TABS.filter(
                (tab) => tab.id !== 'objective' || hasObjectiveAssessment,
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={activeSection === tab.id}
                  className={`pc-section-tab${
                    activeSection === tab.id ? ' is-active' : ''
                  }`}
                  onClick={() => setActiveSection(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* 1. Individual Paper Findings */}
            {showSection('papers') ? (
              <div className="pc-results">
                <div className="pc-section-heading-row">
                  <h2 className="pc-section-heading">Individual Paper Findings</h2>
                  <span className="pc-type-badge is-fact">Extracted facts</span>
                </div>
                <div className="pc-papers-grid">
                  {result.papers.map((paper) => (
                    <article key={paper.document_id} className="pc-paper-card">
                      <div className="pc-paper-card-top">
                        <span className="pc-paper-label">{paper.paper_label}</span>
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <h3 className="pc-paper-card-title">{paper.filename}</h3>
                          <p className="pc-card-hint">
                            {paper.total_pages} pages &middot; {paper.chunks_analyzed}{' '}
                            passages analyzed
                            {paper.truncated_for_context ? ' (budgeted)' : ''}
                          </p>
                        </div>
                      </div>

                      <div>
                        <div className="pc-field-label">Overview</div>
                        <p className={fieldTextClass(paper.summary)}>
                          {paper.summary?.text}
                        </p>
                        <CitationPills
                          citations={paper.summary?.citations}
                          docMap={docMap}
                          onOpenPage={onPreviewDocument}
                        />
                      </div>

                      <div className="pc-field-list">
                        {PROFILE_FIELDS.map(([key, label]) => {
                          const field = paper.extracted_facts?.[key]
                          const breakdown =
                            key === 'datasets' ? paper.dataset_breakdown : null
                          const roleEntries = breakdown
                            ? Object.entries(breakdown).filter(
                                ([, role]) => role?.found,
                              )
                            : []
                          return (
                            <div key={key} className="pc-field-item">
                              <div className="pc-field-label">{label}</div>
                              <p className={fieldTextClass(field)}>
                                {field?.text || 'Not found in provided passages.'}
                              </p>
                              <CitationPills
                                citations={field?.citations}
                                docMap={docMap}
                                onOpenPage={onPreviewDocument}
                              />
                              {roleEntries.length > 0 ? (
                                <ul className="pc-insight-list" style={{ marginTop: 6 }}>
                                  {roleEntries.map(([roleKey, role]) => (
                                    <li key={roleKey} className="pc-insight-basis">
                                      <strong>{role.label}:</strong> {role.text}
                                      <CitationPills
                                        citations={role.citations}
                                        docMap={docMap}
                                        onOpenPage={onPreviewDocument}
                                      />
                                    </li>
                                  ))}
                                </ul>
                              ) : null}
                            </div>
                          )
                        })}

                        {paper.objective_relevance ? (
                          <div className="pc-field-item">
                            <div className="pc-field-label">
                              Relevance to Your Objective
                            </div>
                            <p
                              className={`pc-field-text${
                                paper.objective_relevance.found ? '' : ' is-missing'
                              }`}
                            >
                              {paper.objective_relevance.text}
                            </p>
                            <CitationPills
                              citations={paper.objective_relevance.citations}
                              docMap={docMap}
                              onOpenPage={onPreviewDocument}
                            />
                          </div>
                        ) : null}
                      </div>

                      {Array.isArray(paper.evidence_passages) &&
                      paper.evidence_passages.length > 0 ? (
                        <details className="pc-evidence-details">
                          <summary>
                            View {paper.evidence_passages.length} source passages
                          </summary>
                          {paper.evidence_passages.map((passage) => (
                            <div
                              key={passage.source_id}
                              className="pc-evidence-passage"
                            >
                              <strong>
                                [{passage.source_id}]{' '}
                                {passage.page_verified !== false &&
                                typeof passage.page_number === 'number'
                                  ? `Page ${passage.page_number}`
                                  : 'Page unavailable'}
                              </strong>
                              : {passage.excerpt}
                            </div>
                          ))}
                        </details>
                      ) : null}
                    </article>
                  ))}
                </div>
              </div>
            ) : null}

            {/* 2. Comparison Table */}
            {showSection('table') ? (
              <div className="pc-results">
                <div className="pc-section-heading-row">
                  <h2 className="pc-section-heading">Side-by-Side Comparison Table</h2>
                  <span className="pc-type-badge is-fact">Extracted facts</span>
                </div>
                <div className="pc-table-wrap">
                  <table className="pc-table">
                    <thead>
                      <tr>
                        <th className="pc-dim-col">Dimension</th>
                        {result.papers.map((paper) => (
                          <th key={paper.document_id}>
                            <span className="pc-paper-label" style={{ marginRight: 6 }}>
                              {paper.paper_label}
                            </span>
                            {paper.filename}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {result.comparison_table.map((row) => (
                        <tr key={row.dimension}>
                          <td className="pc-dim-col">{row.label}</td>
                          {result.papers.map((paper) => {
                            const cell = row.values?.[paper.document_id]
                            return (
                              <td key={paper.document_id}>
                                <p className={fieldTextClass(cell)}>
                                  {cell?.text || 'Not found in provided passages.'}
                                </p>
                                <CitationPills
                                  citations={cell?.citations}
                                  docMap={docMap}
                                  onOpenPage={onPreviewDocument}
                                />
                              </td>
                            )
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}

            {/* 3. Similarities & Differences */}
            {showSection('synthesis') ? (
              <div className="pc-two-col">
                <div className="pc-card">
                  <div className="pc-section-heading-row">
                    <h2 className="pc-card-title">Similarities Between Papers</h2>
                    <span className="pc-type-badge is-interpretation">
                      AI interpretation
                    </span>
                  </div>
                  {result.synthesis.similarities?.length ? (
                    <ul className="pc-insight-list">
                      {result.synthesis.similarities.map((item, idx) => (
                        <li key={idx} className="pc-insight-item">
                          {item.category_label ? (
                            <div className="pc-insight-meta">
                              {item.category_label}
                            </div>
                          ) : null}
                          <p className="pc-insight-text">{item.statement}</p>
                          <CitationPills
                            citations={item.citations}
                            docMap={docMap}
                            onOpenPage={onPreviewDocument}
                          />
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="pc-field-text is-missing">
                      No grounded similarities identified from the extracted profiles.
                    </p>
                  )}
                </div>

                <div className="pc-card">
                  <div className="pc-section-heading-row">
                    <h2 className="pc-card-title">Differences Between Papers</h2>
                    <span className="pc-type-badge is-interpretation">
                      AI interpretation
                    </span>
                  </div>
                  {result.synthesis.differences?.length ? (
                    <ul className="pc-insight-list">
                      {result.synthesis.differences.map((item, idx) => (
                        <li key={idx} className="pc-insight-item">
                          {item.category_label || item.aspect ? (
                            <div className="pc-insight-meta">
                              {item.category_label || item.aspect}
                              {item.category_label && item.aspect
                                ? ` · ${item.aspect}`
                                : ''}
                            </div>
                          ) : null}
                          <p className="pc-insight-text">{item.statement}</p>
                          <CitationPills
                            citations={item.citations}
                            docMap={docMap}
                            onOpenPage={onPreviewDocument}
                          />
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="pc-field-text is-missing">
                      No grounded differences identified from the extracted profiles.
                    </p>
                  )}
                </div>
              </div>
            ) : null}

            {/* 4. Conflicts, Research Gaps & Future Opportunities */}
            {showSection('conflicts_gaps') ? (
              <div className="pc-results">
                <div className="pc-card">
                  <div className="pc-section-heading-row">
                    <h2 className="pc-card-title">Conflicting Claims</h2>
                    <span className="pc-type-badge is-conflict">
                      Requires cross-paper evidence
                    </span>
                  </div>
                  {result.synthesis.conflicts?.length ? (
                    result.synthesis.conflicts.map((conflict, idx) => (
                      <div key={idx} className="pc-conflict-card">
                        <strong>{conflict.topic}</strong>
                        <p className="pc-insight-text">{conflict.statement}</p>
                        <div className="pc-conflict-positions">
                          {conflict.positions.map((pos, pidx) => (
                            <div key={pidx} className="pc-conflict-pos">
                              <div className="pc-insight-meta">
                                {pos.paper_label}: {pos.document_name}
                              </div>
                              <p className="pc-field-text">{pos.claim}</p>
                              <CitationPills
                                citations={pos.citations}
                                docMap={docMap}
                                onOpenPage={onPreviewDocument}
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    ))
                  ) : (
                    <p className="pc-field-text is-missing">
                      No conflicting claims verified across two or more papers in the
                      retrieved passages.
                    </p>
                  )}
                </div>

                <div className="pc-card">
                  <div className="pc-section-heading-row">
                    <h2 className="pc-card-title">Acknowledged Limitations</h2>
                    <span className="pc-type-badge is-fact">
                      Explicitly stated by authors
                    </span>
                  </div>
                  {result.synthesis.acknowledged_limitations?.length ? (
                    <ul className="pc-insight-list">
                      {result.synthesis.acknowledged_limitations.map((item, idx) => (
                        <li key={idx} className="pc-insight-item">
                          <div className="pc-insight-meta">
                            {item.paper_label}: {item.document_name}
                          </div>
                          <p className="pc-insight-text">{item.statement}</p>
                          <CitationPills
                            citations={item.citations}
                            docMap={docMap}
                            onOpenPage={onPreviewDocument}
                          />
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="pc-field-text is-missing">
                      No explicit limitations were extracted from the retrieved passages.
                    </p>
                  )}
                </div>

                <div className="pc-two-col">
                  <div className="pc-card">
                    <div className="pc-section-heading-row">
                      <h2 className="pc-card-title">Potential Research Gaps</h2>
                      <span className="pc-type-badge is-interpretation">
                        AI-inferred potential gap
                      </span>
                    </div>
                    {result.synthesis.research_gaps?.length ? (
                      <ul className="pc-insight-list">
                        {result.synthesis.research_gaps.map((gap, idx) => (
                          <li key={idx} className="pc-insight-item">
                            <p className="pc-insight-text">{gap.statement}</p>
                            {gap.papers_cover ? (
                              <p className="pc-insight-basis">
                                <strong>Selected papers cover:</strong>{' '}
                                {gap.papers_cover}
                              </p>
                            ) : null}
                            {gap.unaddressed_aspect ? (
                              <p className="pc-insight-basis">
                                <strong>Unaddressed among selected papers:</strong>{' '}
                                {gap.unaddressed_aspect}
                              </p>
                            ) : gap.evidence_basis ? (
                              <p className="pc-insight-basis">
                                Basis: {gap.evidence_basis}
                              </p>
                            ) : null}
                            <CitationPills
                              citations={gap.citations}
                              docMap={docMap}
                              onOpenPage={onPreviewDocument}
                            />
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="pc-field-text is-missing">
                        No defensible unaddressed research gap identified among the
                        selected papers after checking acknowledged limitations.
                      </p>
                    )}
                  </div>

                  <div className="pc-card">
                    <div className="pc-section-heading-row">
                      <h2 className="pc-card-title">Future Research Opportunities</h2>
                      <span className="pc-type-badge is-interpretation">
                        AI interpretation
                      </span>
                    </div>
                    {result.synthesis.future_opportunities?.length ? (
                      <ul className="pc-insight-list">
                        {result.synthesis.future_opportunities.map((item, idx) => (
                          <li key={idx} className="pc-insight-item">
                            <p className="pc-insight-text">{item.statement}</p>
                            <CitationPills
                              citations={item.citations}
                              docMap={docMap}
                              onOpenPage={onPreviewDocument}
                            />
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="pc-field-text is-missing">
                        No future opportunities inferred from the supplied passages.
                      </p>
                    )}
                  </div>
                </div>
              </div>
            ) : null}

            {/* 5. Research Objective Suitability */}
            {hasObjectiveAssessment && showSection('objective') ? (
              <div className="pc-card">
                <div className="pc-section-heading-row">
                  <div>
                    <h2 className="pc-card-title">
                      Assessment for Your Research Objective
                    </h2>
                    <p className="pc-card-hint">
                      Objective: &ldquo;{result.research_objective}&rdquo;
                    </p>
                  </div>
                  <span className="pc-type-badge is-interpretation">
                    AI interpretation
                  </span>
                </div>

                {result.synthesis.objective_assessment.most_relevant_papers
                  ?.length ? (
                  <div>
                    <div className="pc-field-label">Paper Suitability</div>
                    <ul className="pc-insight-list">
                      {result.synthesis.objective_assessment.most_relevant_papers.map(
                        (item, idx) => (
                          <li key={idx} className="pc-insight-item">
                            <div className="pc-insight-meta">
                              <DocumentIcon size={12} /> {item.paper_label}:{' '}
                              {item.document_name}
                            </div>
                            <p className="pc-insight-text">{item.reason}</p>
                            <CitationPills
                              citations={item.citations}
                              docMap={docMap}
                              onOpenPage={onPreviewDocument}
                            />
                          </li>
                        ),
                      )}
                    </ul>
                  </div>
                ) : null}

                <div className="pc-two-col">
                  {result.synthesis.objective_assessment.useful_methodologies
                    ?.length ? (
                    <div>
                      <div className="pc-field-label">Useful Methodologies</div>
                      <ul className="pc-insight-list">
                        {result.synthesis.objective_assessment.useful_methodologies.map(
                          (item, idx) => (
                            <li key={idx} className="pc-insight-item">
                              <p className="pc-insight-text">{item.statement}</p>
                              <CitationPills
                                citations={item.citations}
                                docMap={docMap}
                                onOpenPage={onPreviewDocument}
                              />
                            </li>
                          ),
                        )}
                      </ul>
                    </div>
                  ) : null}

                  {result.synthesis.objective_assessment.supporting_findings
                    ?.length ? (
                    <div>
                      <div className="pc-field-label">Supporting Findings</div>
                      <ul className="pc-insight-list">
                        {result.synthesis.objective_assessment.supporting_findings.map(
                          (item, idx) => (
                            <li key={idx} className="pc-insight-item">
                              <p className="pc-insight-text">{item.statement}</p>
                              <CitationPills
                                citations={item.citations}
                                docMap={docMap}
                                onOpenPage={onPreviewDocument}
                              />
                            </li>
                          ),
                        )}
                      </ul>
                    </div>
                  ) : null}
                </div>

                {result.synthesis.objective_assessment
                  .guiding_limitations_and_questions?.length ? (
                  <div>
                    <div className="pc-field-label">
                      Limitations &amp; Unanswered Questions to Guide Next Steps
                    </div>
                    <ul className="pc-insight-list">
                      {result.synthesis.objective_assessment.guiding_limitations_and_questions.map(
                        (item, idx) => (
                          <li key={idx} className="pc-insight-item">
                            <p className="pc-insight-text">{item.statement}</p>
                            <CitationPills
                              citations={item.citations}
                              docMap={docMap}
                              onOpenPage={onPreviewDocument}
                            />
                          </li>
                        ),
                      )}
                    </ul>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  )
}

export default PaperComparisonPanel
