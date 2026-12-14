/** Markdown + 表格 + KaTeX 数学公式渲染组件（自动兼容 \(...\) 与 \[...\] 语法） */

import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

interface Props {
  content: string;
}

/** 将大模型常见的 \( ... \) 与 \[ ... \] 定界符转为 remark-math 识别的 $ / $$ */
function normalizeMathDelimiters(text: string): string {
  return text
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, expr: string) => `\n$$\n${expr.trim()}\n$$\n`)
    .replace(/\\\((.+?)\\\)/g, (_, expr: string) => `$${expr.trim()}$`);
}

export default function MarkdownMessage({ content }: Props) {
  const normalized = normalizeMathDelimiters(content);
  return (
    <div className="prose-ag break-words">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
        {normalized}
      </ReactMarkdown>
    </div>
  );
}
