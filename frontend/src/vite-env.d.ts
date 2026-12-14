/// <reference types="vite/client" />
import type * as React from "react";

declare module "react" {
  namespace JSX {
    interface IntrinsicElements {
      "model-viewer": React.DetailedHTMLProps<
        React.HTMLAttributes<HTMLElement> & {
          src?: string;
          alt?: string;
          "camera-controls"?: boolean;
          "auto-rotate"?: boolean;
          "auto-rotate-delay"?: number | string;
          "shadow-intensity"?: number | string;
          exposure?: number | string;
        },
        HTMLElement
      >;
    }
  }
}

export {};
