/** 深色极简 3D 模型预览组件（基于本地打包的 @google/model-viewer，无外网 CDN 依赖） */

import { Box, Loader2 } from "lucide-react";

interface Props {
  glbUrl?: string | null;
  apiBase: string;
  height?: number;
  loading?: boolean;
  fallbackText?: string;
  showHint?: boolean;
}

export default function ModelViewer3D({
  glbUrl,
  apiBase,
  height = 280,
  loading = false,
  fallbackText,
  showHint = false,
}: Props) {
  if (loading) {
    return (
      <div
        style={{ height }}
        className="flex flex-col items-center justify-center gap-2 rounded-lg border border-[#232832] bg-[#11141a] text-xs text-[#8b949e]"
      >
        <Loader2 className="h-4 w-4 animate-spin text-[#60a5fa]" />
        <span>正在通过 mclpm(OCC) 渲染三维实体...</span>
      </div>
    );
  }

  if (!glbUrl) {
    return (
      <div
        style={{ height }}
        className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[#262c36] bg-[#11141a] px-4 text-center text-xs text-[#8b949e]"
      >
        <Box className="h-5 w-5 text-[#4b5563]" />
        <span>{fallbackText || "未生成三维网格文件"}</span>
      </div>
    );
  }

  const fullSrc = glbUrl.startsWith("http")
    ? glbUrl
    : `${apiBase.replace(/\/$/, "")}${glbUrl}`;

  return (
    <div className="flex flex-col">
      <div
        style={{ height }}
        className="relative overflow-hidden rounded-lg border border-[#232832] bg-[radial-gradient(circle_at_50%_35%,#1d2330_0%,#0f1218_100%)]"
      >
        <model-viewer
          src={fullSrc}
          alt="EduCAD 3D Model"
          camera-controls
          auto-rotate
          auto-rotate-delay="1800"
          shadow-intensity="0.6"
          exposure="1.15"
          style={{ width: "100%", height: "100%", display: "block" }}
        />
      </div>
      {showHint && (
        <span className="mt-1.5 text-center text-[11px] text-[#6e7681]">
          左键拖拽 360° 旋转 · 滚轮缩放 · 右键平移
        </span>
      )}
    </div>
  );
}
