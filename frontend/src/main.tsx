import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";

import "./styles.css";

/**
 * Application entry point.
 *
 * Initializes the React application and renders the root App component
 * into the DOM element with id "root". Uses React.StrictMode for
 * development-time checks and warnings.
 *
 * @module main
 */
ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
