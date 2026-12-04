// Drop-in embed for any website (no React needed on the host page).
//
//   <script src="https://your-host/doc-chat.js" data-api-url="https://your-api" defer></script>
//
// or, for more control:
//
//   <script src="doc-chat.js"></script>
//   <script>DocChat.mount({ apiUrl: "https://your-api", variant: "inline", target: "#help" })</script>
//
// The widget renders inside a shadow root, so host-page CSS cannot break it and its CSS cannot leak out.
import { createRoot, type Root } from "react-dom/client";
import ChatWidget, { type ChatWidgetProps } from "./widget/ChatWidget";
import css from "./widget/widget.css?inline";

type MountOptions = ChatWidgetProps & { target?: string | HTMLElement };

function mount({ target, ...props }: MountOptions): { unmount: () => void } {
  const host = document.createElement("div");
  host.setAttribute("data-doc-chat", "");
  const parent = typeof target === "string" ? document.querySelector(target) : target;
  (parent ?? document.body).appendChild(host);
  if (parent && props.variant === "inline") host.style.cssText = "display:block;height:100%";

  const shadow = host.attachShadow({ mode: "open" });
  const style = document.createElement("style");
  style.textContent = css;
  const container = document.createElement("div");
  container.style.height = "100%";
  shadow.append(style, container);

  const root: Root = createRoot(container);
  root.render(<ChatWidget {...props} />);
  return {
    unmount() {
      root.unmount();
      host.remove();
    },
  };
}

declare global {
  interface Window { DocChat: { mount: typeof mount } }
}
window.DocChat = { mount };

// auto-mount when loaded with data-api-url
const script = document.currentScript as HTMLScriptElement | null;
const apiUrl = script?.dataset.apiUrl;
if (apiUrl) {
  const go = () =>
    mount({
      apiUrl,
      title: script!.dataset.title,
      subtitle: script!.dataset.subtitle,
      theme: script!.dataset.theme === "auto" ? "auto" : "light",
    });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", go);
  else go();
}
