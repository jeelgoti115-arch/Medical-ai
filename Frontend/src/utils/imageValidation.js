export const ACCEPTED_MIME_TYPES = ['image/png', 'image/jpeg']
export const ACCEPTED_EXTENSIONS = ['.png', '.jpg', '.jpeg']
export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024 // 10 MB

export function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  const kb = bytes / 1024
  if (kb < 1024) return `${kb.toFixed(1)} KB`
  const mb = kb / 1024
  return `${mb.toFixed(2)} MB`
}

export function getFileFormatLabel(file) {
  if (!file) return ''
  if (file.type === 'image/png') return 'PNG'
  if (file.type === 'image/jpeg') return 'JPG'
  const name = (file.name || '').toLowerCase()
  if (name.endsWith('.png')) return 'PNG'
  if (name.endsWith('.jpg') || name.endsWith('.jpeg')) return 'JPG'
  return 'Unknown'
}

export function validateImageFile(file) {
  if (!file) {
    return {
      valid: false,
      title: 'No file selected',
      message: 'Choose a PNG or JPG image to preview.',
    }
  }

  const fileName = (file.name || '').toLowerCase()
  const hasValidMime = ACCEPTED_MIME_TYPES.includes(file.type)
  const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => fileName.endsWith(ext))

  if (fileName.endsWith('.dcm') || file.type === 'application/dicom') {
    return {
      valid: false,
      title: 'DICOM files are not supported',
      message:
        'This image-only MVP accepts PNG and JPG images only. Export or convert the radiograph to PNG or JPG before uploading.',
    }
  }

  // Require matching MIME when provided by the browser, and valid extension if MIME is empty.
  if (file.type ? !hasValidMime : !hasValidExt) {
    return {
      valid: false,
      title: 'Unsupported file format',
      message: `"${file.name}" cannot be loaded. Please upload a PNG (.png) or JPEG (.jpg, .jpeg) image.`,
    }
  }

  if (file.size === 0) {
    return {
      valid: false,
      title: 'Empty file',
      message: `"${file.name}" appears to be empty (0 bytes). Choose a valid PNG or JPG image.`,
    }
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      valid: false,
      title: 'File exceeds size limit',
      message: `"${file.name}" is ${formatFileSize(file.size)}. Maximum supported size is ${formatFileSize(MAX_FILE_SIZE_BYTES)}.`,
    }
  }

  return { valid: true }
}

export function loadImageDimensions(objectUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => {
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        resolve({ width: img.naturalWidth, height: img.naturalHeight })
      } else {
        reject(new Error('Image has invalid dimensions.'))
      }
    }
    img.onerror = () => {
      reject(new Error('The selected file could not be decoded as a PNG or JPG image.'))
    }
    img.src = objectUrl
  })
}
