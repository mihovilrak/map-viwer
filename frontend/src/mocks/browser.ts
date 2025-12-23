import { setupWorker } from "msw/browser";
import { handlers } from "./handlers";

/**
 * MSW worker for browser environment (Storybook).
 *
 * This sets up the mock service worker to intercept HTTP requests
 * in the browser during Storybook development.
 */
export const worker = setupWorker(...handlers);
