import { render } from "preact";
import App from "./App";
import { Toaster } from "./toast";

import "./styles.css";

/**
 * Application entry point.
 *
 * Renders the root {@link App} component and the toast container into the
 * element with id "root".
 *
 * @module main
 */
render(
  <>
    <App />
    <Toaster />
  </>,
  document.getElementById("root") as HTMLElement,
);
