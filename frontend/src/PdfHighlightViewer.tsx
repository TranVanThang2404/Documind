import React, { useState, useEffect, useRef } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import { Loader2, ZoomIn, ZoomOut } from 'lucide-react';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import 'react-pdf/dist/Page/TextLayer.css';

// Cấu hình PDF.js worker từ CDN khớp phiên bản
pdfjs.GlobalWorkerOptions.workerSrc = `https://unpkg.com/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.mjs`;

export interface BBoxData {
  x0?: number;
  y0?: number;
  x1?: number;
  y1?: number;
  width?: number;
  height?: number;
}

interface PdfHighlightViewerProps {
  fileUrl: string;
  currentPage: number;
  onPageChange: (page: number) => void;
  onNumPagesLoad?: (numPages: number) => void;
  activeBBox?: BBoxData | null;
}

export const PdfHighlightViewer: React.FC<PdfHighlightViewerProps> = ({
  fileUrl,
  currentPage,
  onPageChange,
  onNumPagesLoad,
  activeBBox,
}) => {
  const [numPages, setNumPages] = useState<number>(0);
  const [containerWidth, setContainerWidth] = useState<number>(560);
  const [scale, setScale] = useState<number>(1.0);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const highlightRef = useRef<HTMLDivElement | null>(null);

  // Tự động đo chiều rộng khung chứa để PDF luôn vừa khít màn hình
  useEffect(() => {
    const updateWidth = () => {
      if (containerRef.current) {
        const w = containerRef.current.clientWidth - 36;
        if (w > 200) setContainerWidth(w);
      }
    };
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    if (containerRef.current) observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  // Cuộn mượt tới vùng bôi vàng khi người dùng bấm vào trích dẫn
  useEffect(() => {
    if (activeBBox && highlightRef.current) {
      const timer = setTimeout(() => {
        highlightRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [activeBBox, currentPage]);

  const handleLoadSuccess = ({ numPages: total }: { numPages: number }) => {
    setNumPages(total);
    if (onNumPagesLoad) onNumPagesLoad(total);
    if (currentPage > total) onPageChange(1);
  };

  // Tính toán vị trí khung highlight theo phần trăm (%) khớp chính xác với canvas trang PDF
  const hasValidBBox =
    activeBBox &&
    typeof activeBBox.x0 === 'number' &&
    typeof activeBBox.y0 === 'number' &&
    typeof activeBBox.x1 === 'number' &&
    typeof activeBBox.y1 === 'number' &&
    typeof activeBBox.width === 'number' &&
    activeBBox.width > 0 &&
    typeof activeBBox.height === 'number' &&
    activeBBox.height > 0;

  const highlightStyle: React.CSSProperties | undefined = hasValidBBox
    ? {
        left: `${Math.max(0, ((activeBBox.x0! - 3) / activeBBox.width!) * 100)}%`,
        top: `${Math.max(0, ((activeBBox.y0! - 2) / activeBBox.height!) * 100)}%`,
        width: `${Math.min(100, ((activeBBox.x1! - activeBBox.x0! + 6) / activeBBox.width!) * 100)}%`,
        height: `${Math.min(100, ((activeBBox.y1! - activeBBox.y0! + 4) / activeBBox.height!) * 100)}%`,
      }
    : undefined;

  return (
    <div
      ref={containerRef}
      className="relative flex h-full w-full flex-col items-center overflow-y-auto bg-slate-900/95 p-4"
    >
      {/* Thanh công cụ Zoom nổi góc dưới */}
      <div className="fixed bottom-5 z-20 flex items-center gap-2 rounded-full border border-slate-700/80 bg-[#0F1523]/90 px-3.5 py-1.5 text-xs text-slate-300 shadow-xl backdrop-blur">
        <button
          onClick={() => setScale((s) => Math.max(0.6, +(s - 0.15).toFixed(2)))}
          className="rounded p-1 hover:bg-slate-800 hover:text-white"
          title="Thu nhỏ"
        >
          <ZoomOut className="h-3.5 w-3.5" />
        </button>
        <span className="min-w-[44px] text-center font-mono text-[11px]">
          {Math.round(scale * 100)}%
        </span>
        <button
          onClick={() => setScale((s) => Math.min(2.0, +(s + 0.15).toFixed(2)))}
          className="rounded p-1 hover:bg-slate-800 hover:text-white"
          title="Phóng to"
        >
          <ZoomIn className="h-3.5 w-3.5" />
        </button>
        {numPages > 0 && (
          <span className="ml-1 border-l border-slate-700 pl-2 text-[11px] text-slate-400">
            Tổng {numPages} trang
          </span>
        )}
      </div>

      <Document
        file={fileUrl}
        onLoadSuccess={handleLoadSuccess}
        loading={
          <div className="flex h-64 flex-col items-center justify-center text-slate-400">
            <Loader2 className="mb-2 h-7 w-7 animate-spin text-indigo-400" />
            <span className="text-xs">Đang tải trang tài liệu...</span>
          </div>
        }
        error={
          <div className="mt-10 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
            Không thể hiển thị tài liệu PDF. Vui lòng thử tải lại trang.
          </div>
        }
      >
        {/* inline-block + leading-none khóa kích thước khung bọc bằng đúng canvas PDF */}
        <div className="relative inline-block overflow-hidden rounded-lg leading-none shadow-2xl ring-1 ring-slate-700 select-text">
          <Page
            pageNumber={currentPage}
            width={containerWidth * scale}
            renderTextLayer={true}
            renderAnnotationLayer={true}
          />

          {/* Lớp phủ Highlight BBox màu vàng phát sáng khớp 100% canvas */}
          {highlightStyle && (
            <div
              ref={highlightRef}
              style={highlightStyle}
              className="pointer-events-none absolute z-10 rounded bg-amber-400/30 ring-2 ring-amber-400 shadow-[0_0_16px_rgba(251,191,36,0.65)] transition-all duration-300"
            />
          )}
        </div>
      </Document>
    </div>
  );
};