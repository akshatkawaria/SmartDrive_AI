import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "@fontsource-variable/host-grotesk";
import "@fontsource/atkinson-hyperlegible-mono/latin-400.css";
import "./styles.css";
import "./motion.css";
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
