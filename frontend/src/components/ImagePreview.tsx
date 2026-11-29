import { useRef, useState, type ChangeEvent, type MouseEvent, type WheelEvent } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  RefreshCw,
  Trash2,
  Move,
} from 'lucide-react';
import type { SelectedImagePayload } from './ImageUploader';

interface ImagePreviewProps {
  image: SelectedImagePayload;
  disabled?: boolean;
  onReplace: (payload: SelectedImagePayload) => void;
  onRemove: () => void;
}

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.35;

export function ImagePreview({
  image,
  disabled = false,
  onReplace,
  onRemove,
}: ImagePreviewProps) {
  const replaceInputRef = useRef<HTMLInputElement>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const panOrigin = useRef({ x: 0, y: 0 });
  const [replaceError, setReplaceError] = useState<string | null>(null);

  const handleZoomIn = () => {
    setZoom((prev) => Math.min(MAX_ZOOM, Number((prev + ZOOM_STEP).toFixed(2))));
  };

  const handleZoomOut = () => {
    setZoom((prev) => {
      const next = Math.max(MIN_ZOOM, Number((prev - ZOOM_STEP).toFixed(2)));
      if (next === 1) setPan({ x: 0, y: 0 });
      return next;
    });
  };

  const handleResetZoom = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleWheelZoom = (e: WheelEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (e.ctrlKey || zoom > 1) {
      e.preventDefault();
      if (e.deltaY < 0) {
        handleZoomIn();
      } else {
        handleZoomOut();
      }
    }
  };

  const handleMouseDown = (e: MouseEvent<HTMLDivElement>) => {
    if (zoom <= 1) return;
    setIsPanning(true);
    panOrigin.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
  };

  const handleMouseMove = (e: MouseEvent<HTMLDivElement>) => {
    if (!isPanning || zoom <= 1) return;
    setPan({
      x: e.clientX - panOrigin.current.x,
      y: e.clientY - panOrigin.current.y,
    });
  };

  const stopPanning = () => setIsPanning(false);

  const handleFileReplace = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;

    setReplaceError(null);
    const lower = file.name.toLowerCase();
    if (!['.jpg', '.jpeg', '.png'].some((ext) => lower.endsWith(ext))) {
      setReplaceError('Unsupported format. Choose a JPG, JPEG, or PNG file.');
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result as string;
      const img = new Image();
      img.onerror = () => setReplaceError('Could not decode selected image.');
      img.onload = () => {
        handleResetZoom();
        onReplace({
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

  const fileSizeLabel =
    image.file.size >= 1024 * 1024
      ? `${(image.file.size / (1024 * 1024)).toFixed(2)} MB`
      : `${Math.round(image.file.size / 1024)} KB`;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-4 shadow-xs sm:p-5"
    >
      <input
        ref={replaceInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        onChange={handleFileReplace}
        className="sr-only"
      />

      {/* Top Toolbar */}
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-3 border-b border-[#ECEEE8] pb-3.5">
        <div className="min-w-0">
          <p className="truncate font-heading text-sm font-semibold text-[#252C28]">
            {image.file.name}
          </p>
          <p className="mt-0.5 font-mono-tabular text-xs text-[#6B736D]">
            {image.width} × {image.height} px &middot; {fileSizeLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Zoom Controls */}
          <div className="flex h-9 items-center rounded-lg border border-[#E2E4DD] bg-[#F8F8F5] px-0.5">
            <button
              type="button"
              onClick={handleZoomOut}
              disabled={disabled || zoom <= MIN_ZOOM}
              title="Zoom out"
              aria-label="Zoom out"
              className="rounded-md p-1.5 text-[#49514B] transition-colors hover:bg-[#E9ECE6] disabled:opacity-40"
            >
              <ZoomOut className="h-4 w-4" />
            </button>
            <span className="font-mono-tabular min-w-[3.25rem] text-center text-xs font-medium text-[#303833]">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={handleZoomIn}
              disabled={disabled || zoom >= MAX_ZOOM}
              title="Zoom in"
              aria-label="Zoom in"
              className="rounded-md p-1.5 text-[#49514B] transition-colors hover:bg-[#E9ECE6] disabled:opacity-40"
            >
              <ZoomIn className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleResetZoom}
              disabled={disabled || (zoom === 1 && pan.x === 0 && pan.y === 0)}
              title="Reset zoom"
              aria-label="Reset zoom"
              className="rounded-md p-1.5 text-[#49514B] transition-colors hover:bg-[#E9ECE6] disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          <button
            type="button"
            disabled={disabled}
            onClick={() => replaceInputRef.current?.click()}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#DCE0D8] bg-[#F3F2EC] px-3 text-xs font-medium text-[#303833] transition-colors hover:bg-[#E7E9E1] active:scale-[0.98] disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Replace
          </button>

          <button
            type="button"
            disabled={disabled}
            onClick={onRemove}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#E6D5CF] bg-[#FAF4F2] px-3 text-xs font-medium text-[#8D4226] transition-colors hover:bg-[#F4E7E2] active:scale-[0.98] disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Remove
          </button>
        </div>
      </div>

      {/* Main Retinal Viewing Viewport */}
      <div
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={stopPanning}
        onMouseLeave={stopPanning}
        onWheel={handleWheelZoom}
        className={`relative flex h-[380px] w-full items-center justify-center overflow-hidden rounded-xl border border-[#2C332F]/20 bg-[#121614] select-none sm:h-[460px] lg:h-[520px] ${
          zoom > 1 ? (isPanning ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-default'
        }`}
      >
        <AnimatePresence mode="wait">
          <motion.img
            key={image.dataUrl.slice(0, 64) + image.file.name}
            src={image.dataUrl}
            alt="Uploaded retinal fundus preview"
            draggable={false}
            initial={{ opacity: 0.4, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.25 }}
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transition: isPanning ? 'none' : 'transform 160ms ease-out',
            }}
            className="max-h-full max-w-full object-contain"
          />
        </AnimatePresence>

        {zoom > 1 && (
          <div className="pointer-events-none absolute bottom-3 left-3 inline-flex items-center gap-1.5 rounded-md bg-[#121614]/85 px-2.5 py-1 text-[11px] text-[#DCE6DC] backdrop-blur-xs">
            <Move className="h-3 w-3" />
            Drag to inspect zoomed region
          </div>
        )}
      </div>

      {replaceError && (
        <p role="alert" className="mt-2.5 text-xs text-[#8D4226]">
          {replaceError}
        </p>
      )}
    </motion.div>
  );
}
