import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Upload, AlertCircle, FileImage } from 'lucide-react';

const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png'];
const ACCEPTED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];
const MAX_FILE_BYTES = 25 * 1024 * 1024;

export interface SelectedImagePayload {
  file: File;
  dataUrl: string;
  width: number;
  height: number;
}

interface ImageUploaderProps {
  onImageSelected: (payload: SelectedImagePayload) => void;
}

export function ImageUploader({ onImageSelected }: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isReading, setIsReading] = useState(false);

  const validateAndLoadFile = (file: File) => {
    setValidationError(null);
    const lowerName = file.name.toLowerCase();
    const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    const hasValidMime =
      !file.type || ACCEPTED_MIME_TYPES.includes(file.type.toLowerCase());

    if (!hasValidExt || !hasValidMime) {
      setValidationError(
        'Unsupported file format. Please select a JPG, JPEG, or PNG retinal fundus image.'
      );
      return;
    }

    if (file.size === 0) {
      setValidationError('The selected file appears to be empty.');
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setValidationError('File exceeds the 25 MB maximum upload size.');
      return;
    }

    setIsReading(true);
    const reader = new FileReader();
    reader.onerror = () => {
      setIsReading(false);
      setValidationError('Unable to read the selected file from disk.');
    };
    reader.onload = () => {
      const dataUrl = reader.result as string;
      const img = new Image();
      img.onerror = () => {
        setIsReading(false);
        setValidationError(
          'The file could not be decoded as a valid image. Please check the file integrity.'
        );
      };
      img.onload = () => {
        setIsReading(false);
        onImageSelected({
          file,
          dataUrl,
          width: img.naturalWidth,
          height: img.naturalHeight,
        });
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      validateAndLoadFile(file);
    }
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      validateAndLoadFile(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  return (
    <div className="flex h-full flex-col justify-center">
      <motion.div
        animate={{
          scale: isDragging ? 1.008 : 1,
          borderColor: isDragging ? '#244C43' : '#CFD5CD',
        }}
        transition={{ duration: 0.18 }}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className={`group bg-clinical-grid relative flex min-h-[420px] flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center shadow-xs transition-colors duration-200 sm:min-h-[500px] ${
          isDragging
            ? 'bg-[#EDF3EE]/95 shadow-sm'
            : 'bg-[#FFFFFF] hover:border-[#9DB0A0] hover:bg-[#FAFBF9]'
        }`}
      >
        {/* Subtle corner optical framing marks */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-4 left-4 h-4 w-4 rounded-tl border-t-2 border-l-2 border-[#C7D1C6] transition-colors group-hover:border-[#244C43]/40"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-4 right-4 h-4 w-4 rounded-tr border-t-2 border-r-2 border-[#C7D1C6] transition-colors group-hover:border-[#244C43]/40"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute bottom-4 left-4 h-4 w-4 rounded-bl border-b-2 border-l-2 border-[#C7D1C6] transition-colors group-hover:border-[#244C43]/40"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute right-4 bottom-4 h-4 w-4 rounded-br border-r-2 border-b-2 border-[#C7D1C6] transition-colors group-hover:border-[#244C43]/40"
        />

        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          onChange={handleFileChange}
          className="sr-only"
          id="fundus-file-input"
        />

        <div
          className={`flex h-14 w-14 items-center justify-center rounded-2xl border transition-all duration-200 ${
            isDragging
              ? 'scale-105 border-[#244C43]/40 bg-[#DCE6DC] text-[#244C43]'
              : 'border-[#D4DDD4] bg-[#F3F2EC] text-[#244C43] group-hover:-translate-y-0.5 group-hover:bg-[#E8EFE8]'
          }`}
        >
          {isReading ? (
            <FileImage className="h-6 w-6 animate-pulse" />
          ) : (
            <Upload className="h-6 w-6" />
          )}
        </div>

        <h2 className="font-heading mt-5 text-xl font-semibold text-[#252C28]">
          {isReading
            ? 'Validating retinal photograph...'
            : isDragging
              ? 'Release to load fundus photograph'
              : 'Upload a retinal fundus image'}
        </h2>
        <p className="mt-2 max-w-md text-sm leading-relaxed text-[#5C645E]">
          Drag and drop a fundus photograph here, or browse your local files to inspect
          and evaluate diabetic retinopathy severity.
        </p>

        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            disabled={isReading}
            onClick={() => inputRef.current?.click()}
            className="inline-flex h-11 items-center gap-2 rounded-lg bg-[#244C43] px-5 text-sm font-medium text-[#F8F8F5] shadow-xs transition-all hover:bg-[#1B3B34] active:scale-[0.98] disabled:opacity-60"
          >
            Select Image File
          </button>
        </div>

        <div className="mt-7 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 border-t border-[#E6E8E2] pt-5 text-xs text-[#6B736D]">
          <span>Supported: JPG, JPEG, PNG</span>
          <span aria-hidden="true">&middot;</span>
          <span>Maximum size: 25 MB</span>
          <span aria-hidden="true">&middot;</span>
          <span>Preserves original aspect ratio</span>
        </div>
      </motion.div>

      <AnimatePresence>
        {validationError && (
          <motion.div
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            role="alert"
            className="mt-4 flex items-start gap-2.5 rounded-xl border border-[#E5C2B7] bg-[#FAEEEA] px-4 py-3 text-sm text-[#853B24]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{validationError}</span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
