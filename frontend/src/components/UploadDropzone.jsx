import { useRef, useState } from 'react'
import { UploadArrowIcon } from './Icons.jsx'

function UploadDropzone({
  fileInputRef,
  uploading,
  uploadProgress,
  uploadPhase,
  onFileSelect,
}) {
  const [isDragOver, setIsDragOver] = useState(false)
  const dragDepthRef = useRef(0)

  function openPicker() {
    if (uploading) return
    fileInputRef.current?.click()
  }

  function handleInputChange(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (file) {
      onFileSelect(file)
    }
  }

  function handleDragEnter(event) {
    event.preventDefault()
    event.stopPropagation()
    if (uploading) return
    dragDepthRef.current += 1
    setIsDragOver(true)
  }

  function handleDragOver(event) {
    event.preventDefault()
    event.stopPropagation()
    if (!uploading) {
      event.dataTransfer.dropEffect = 'copy'
    }
  }

  function handleDragLeave(event) {
    event.preventDefault()
    event.stopPropagation()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)
    if (dragDepthRef.current === 0) {
      setIsDragOver(false)
    }
  }

  function handleDrop(event) {
    event.preventDefault()
    event.stopPropagation()
    dragDepthRef.current = 0
    setIsDragOver(false)
    if (uploading) return

    const file = event.dataTransfer.files?.[0]
    if (file) {
      onFileSelect(file)
    }
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      openPicker()
    }
  }

  const stateClass = `${isDragOver ? ' is-dragover' : ''}${
    uploading ? ' is-uploading' : ''
  }`

  return (
    <div
      className={`upload-dropzone${stateClass}`}
      role="button"
      tabIndex={uploading ? -1 : 0}
      aria-label="PDF upload dropzone"
      aria-disabled={uploading}
      aria-busy={uploading}
      onClick={openPicker}
      onKeyDown={handleKeyDown}
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,application/pdf"
        className="upload-file-input"
        tabIndex={-1}
        aria-hidden="true"
        disabled={uploading}
        onChange={handleInputChange}
      />

      <span className="upload-dropzone-icon">
        <UploadArrowIcon size={20} />
      </span>

      {uploading ? (
        <>
          <p className="upload-dropzone-title">
            {uploadPhase === 'processing'
              ? 'Processing & indexing PDF...'
              : `Uploading PDF... ${uploadProgress}%`}
          </p>
          <div className="upload-progress-track" aria-hidden="true">
            <div
              className={`upload-progress-fill${
                uploadPhase === 'processing' ? ' is-indeterminate' : ''
              }`}
              style={
                uploadPhase === 'processing'
                  ? undefined
                  : { width: `${uploadProgress}%` }
              }
            />
          </div>
          <p className="upload-dropzone-subtitle">
            {uploadPhase === 'processing'
              ? 'Extracting text, chunking, and generating embeddings'
              : 'Sending file to local backend'}
          </p>
        </>
      ) : (
        <>
          <p className="upload-dropzone-title">
            {isDragOver
              ? 'Drop PDF to upload'
              : 'Click to upload or drag and drop'}
          </p>
          <p className="upload-dropzone-subtitle">
            PDF files &middot; Local parsing &amp; indexing
          </p>
        </>
      )}
    </div>
  )
}

export default UploadDropzone
