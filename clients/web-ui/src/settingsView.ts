/*
 * Settings screen: engine base URL + the client bearer +
 * reviewer id. Fail-closed: until this screen has been saved, the feed shows it
 * and makes no API call. The base URL is optional (empty = same-origin, the
 * default served-from-the-engine case).
 *
 * Saving with an empty token probes the engine (`probeAuth`) instead of
 * refusing: whether a bearer is needed is the engine's fact, not the
 * operator's, and a keyless loopback engine used to be reachable only by
 * typing a value it would ignore. Every branch of the button reports what
 * happened — silence was the original defect here.
 *
 * A saved key can be copied out again ("Copy key"), because on iOS an
 * installed (home-screen) web app has storage of its own, apart from the
 * browser tab it was added from: the key has to be entered there a second
 * time, and the token field is a password field, which iOS will not copy
 * from. Opened installed with no key, the screen says why it is empty.
 */
import { type EngineSettings, ParticlesApiClient } from "./api";
import {
  isIosHomeScreenApp,
  loadReviewerId,
  loadSettings,
  requestPersistentStorage,
  saveReviewerId,
  saveSettings,
} from "./settings";
import { type ThemeChoice, applyTheme, loadTheme, saveTheme } from "./theme";

export interface SettingsViewDeps {
  onSaved: (settings: EngineSettings, reviewerId: string) => void;
}

export function renderSettings(root: HTMLElement, deps: SettingsViewDeps): void {
  const current = loadSettings();
  const reviewer = loadReviewerId();

  root.innerHTML = "";
  const panel = document.createElement("div");
  panel.className = "settings";

  const h = document.createElement("h2");
  h.textContent = "Engine connection";
  panel.appendChild(h);

  const intro = document.createElement("p");
  intro.className = "hint";
  intro.textContent =
    "The PWA is a thin HTTP client of the Particles engine, fail-closed: it calls nothing until you have saved this screen. When the engine serves this app same-origin, leave the base URL blank. The recommended exposure is a private mesh / SSH tunnel (Tailscale); a token over plain HTTP to a non-loopback host is your risk.";
  panel.appendChild(intro);

  // A home-screen app that opens with no key is most often one added from a
  // Safari tab that has a key: say where that key went. A keyless engine
  // needs no key, so there is nothing to say there.
  if (isIosHomeScreenApp() && !current.bearerToken && !current.allowUnauthenticated) {
    const separate = document.createElement("div");
    separate.className = "banner info";
    separate.textContent =
      "This home-screen app keeps its own storage, apart from the browser's, so a key saved in a browser tab is not here. If a tab is already signed in, open Settings there, tap Copy key, and paste the key below.";
    panel.appendChild(separate);
  }

  const urlInput = field(
    panel,
    "Engine base URL (optional)",
    "Leave blank for same-origin (served from the engine). Or e.g. http://127.0.0.1:8000",
    current.baseUrl,
    "text",
  );

  // The token is a per-client key, minted on the engine's host by
  // `particles engine keys create`; an engine started with PARTICLES_API_KEY
  // also accepts that legacy operator key. There is no mint endpoint (no HTTP
  // route manages keys), so the hint has to name the command: nothing in this
  // app can derive a key.
  const tokenInput = field(
    panel,
    "Bearer token",
    "Paste a key for this device. On the engine's host, run 'particles engine keys create --role operator --principal operator:local --label <this device>' (use your curation.operator_identity if you changed it) and copy the secret from the file it writes; or paste the PARTICLES_API_KEY the engine was started with, if it was. Nothing is minted here. Leave it blank if the engine runs without keys: saving will ask the engine and say so either way. Stored in this browser only (a home-screen app has storage of its own); sent as 'Authorization: Bearer …' on every request.",
    current.bearerToken,
    "password",
  );
  if (current.bearerToken) {
    copyKeyControl(tokenInput, current.bearerToken);
  }

  const reviewerInput = field(
    panel,
    "Reviewer id",
    "Recorded on review resolutions (POST /review reviewer_id). Required before the Resolve gesture.",
    reviewer,
    "text",
  );

  // Appearance is a presentation preference, not connection config: it applies
  // and persists on change, independent of the fail-closed Save below, and
  // gates nothing. The tokens (tokens.css) do the actual theming off the
  // <html data-theme> stamp that applyTheme sets.
  themeField(panel);

  // Every outcome of the button lands here. Before this existed, submitting an
  // empty token re-rendered this same screen (onSaved → renderRoute →
  // !isConfigured → showSettings), which is indistinguishable from a dead
  // button: no error, no change, nothing.
  const status = document.createElement("div");
  status.className = "hint";
  status.hidden = true;
  panel.appendChild(status);

  const say = (cls: "info" | "error", text: string): void => {
    status.className = `banner ${cls}`;
    status.textContent = text;
    status.hidden = false;
  };

  const row = document.createElement("div");
  row.className = "btn-row";
  const save = document.createElement("button");
  save.className = "btn primary";
  save.textContent = "Save & start curating";

  const submit = async (): Promise<void> => {
    const settings: EngineSettings = {
      baseUrl: urlInput.value.trim(),
      bearerToken: tokenInput.value.trim(),
      allowUnauthenticated: false,
    };

    // No token is a legitimate state, not a mistake: a loopback engine started
    // without PARTICLES_API_KEY skips the bearer check entirely. Which engine
    // this is, only the engine knows — so ask it rather than making the
    // operator guess, or making them type a value it would ignore.
    if (!settings.bearerToken) {
      save.disabled = true;
      say("info", "No token entered — asking the engine whether it needs one…");
      const probe = await new ParticlesApiClient(settings).probeAuth();
      save.disabled = false;
      switch (probe.kind) {
        case "open":
          settings.allowUnauthenticated = true;
          break;
        case "token-required":
          say(
            "error",
            "This engine requires a bearer token: it rejected an unauthenticated " +
              "request (401). Create a key for this device with 'particles engine " +
              "keys create' on the engine's host, and paste it here.",
          );
          return;
        case "refuses-unauthenticated":
          say(
            "error",
            "This engine refuses unauthenticated requests from a non-loopback " +
              "client (503). Create a key for this device with 'particles engine " +
              "keys create' on the engine's host, and paste it here.",
          );
          return;
        case "unreachable":
          say("error", `Could not reach the engine — ${probe.detail}`);
          return;
      }
    }

    saveSettings(settings);
    void requestPersistentStorage();
    saveReviewerId(reviewerInput.value.trim());
    deps.onSaved(settings, reviewerInput.value.trim());
  };

  save.onclick = () => {
    void submit();
  };
  row.appendChild(save);
  panel.appendChild(row);

  root.appendChild(panel);
}

/**
 * The "Copy key" button under the token field: copies the *saved* key, never
 * unsaved typing, so what lands on the clipboard is a key this app has used.
 * Shown only when a key is saved.
 */
function copyKeyControl(tokenInput: HTMLInputElement, savedKey: string): void {
  const wrap = tokenInput.parentElement;
  if (!wrap) return;
  const copy = document.createElement("button");
  copy.className = "btn copy-key";
  copy.type = "button";
  copy.textContent = "Copy key";
  const note = document.createElement("div");
  note.className = "hint";
  note.hidden = true;
  copy.onclick = () => {
    const done = (text: string): void => {
      note.textContent = text;
      note.hidden = false;
    };
    const copied = (): void =>
      done(
        "Key copied. Paste it into the other app's settings, then copy something else so the key does not stay on the clipboard.",
      );
    // The selection copy runs first, inside the tap: Safari allows it only
    // there, so it cannot be the fallback of an asynchronous refusal. It also
    // covers a plain-http origin, which has no Clipboard API.
    if (legacyCopy(savedKey)) {
      copied();
      return;
    }
    if (!navigator.clipboard?.writeText) {
      done("Could not copy the key: this browser does not let the app write to the clipboard.");
      return;
    }
    navigator.clipboard
      .writeText(savedKey)
      .then(copied, (e: unknown) => done(`Could not copy the key: ${String(e)}`));
  };
  // Inserted before the field's hint, beside the input it copies from.
  wrap.insertBefore(copy, tokenInput.nextSibling);
  wrap.insertBefore(note, copy.nextSibling);
}

/**
 * Copy through a selected, off-screen text area: the pre-Clipboard-API way,
 * which works wherever the page may copy during a tap. The text area is
 * removed at once, so the key is in the page only for the copy itself, and
 * focus goes back where it was.
 */
function legacyCopy(text: string): boolean {
  const previous = document.activeElement as HTMLElement | null;
  const area = document.createElement("textarea");
  area.value = text;
  area.readOnly = true;
  area.style.position = "fixed";
  area.style.left = "-9999px";
  // iOS zooms the page when a field under 16px takes focus.
  area.style.fontSize = "16px";
  document.body.appendChild(area);
  try {
    area.select();
    area.setSelectionRange(0, text.length); // iOS selects only this way
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    area.remove();
    previous?.focus?.();
  }
}

const THEME_CHOICES: ReadonlyArray<[ThemeChoice, string]> = [
  ["system", "Follow system"],
  ["light", "Light"],
  ["dark", "Dark"],
];

function themeField(parent: HTMLElement): void {
  const wrap = document.createElement("div");
  wrap.className = "field";
  const l = document.createElement("label");
  l.textContent = "Appearance";
  const select = document.createElement("select");
  select.className = "theme-select";
  const current = loadTheme();
  for (const [value, label] of THEME_CHOICES) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = label;
    opt.selected = value === current;
    select.appendChild(opt);
  }
  select.onchange = () => {
    const choice = select.value as ThemeChoice;
    saveTheme(choice);
    applyTheme(choice);
  };
  const h = document.createElement("div");
  h.className = "hint";
  h.textContent =
    "Light, dark, or whatever the device prefers. Applies immediately; stored in this browser only.";
  wrap.append(l, select, h);
  parent.appendChild(wrap);
}

function field(
  parent: HTMLElement,
  label: string,
  hint: string,
  value: string,
  type: "text" | "password",
): HTMLInputElement {
  const wrap = document.createElement("div");
  wrap.className = "field";
  const l = document.createElement("label");
  l.textContent = label;
  const input = document.createElement("input");
  input.type = type;
  input.value = value;
  const h = document.createElement("div");
  h.className = "hint";
  h.textContent = hint;
  wrap.append(l, input, h);
  parent.appendChild(wrap);
  return input;
}
