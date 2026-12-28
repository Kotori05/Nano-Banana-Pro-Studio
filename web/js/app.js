// @ts-check
import { createApp } from "../vendor/vue.esm-browser.prod.js";
import { useStudio } from "./useStudio.js";

const nav = [
  { key: "chat", name: "主页面", icon: "✦" }, { key: "png", name: "PNG 参数读取", icon: "▧" },
  { key: "queue", name: "智能队列", icon: "☷" }, { key: "tasks", name: "后台 / 批量 / 计费", icon: "◷" },
  { key: "gif", name: "GIF 工具", icon: "▦" }, { key: "optimizer", name: "PNG 无损优化", icon: "◇" },
];
const studio = useStudio();
createApp({
  setup() { return { ...studio, nav }; },
  mounted() { this.init(); },
}).mount("#app");
