// web/feedback.js: the Feedback dialog, where a reader reports a problem with a result, suggests a change to the
// page, or says anything else, to the maintainer. From factori.al the page posts the report to the site's relay
// (deploy/factorial/feedback_relay.py), which emails it and keeps nothing.
//
// The functions here before installFeedback know nothing of the page: they build the report, check it against what
// the relay takes, and say what goes with it. tests/web/js/feedback.test.mjs calls them as they are. The page lends
// the dialog what it sends of itself (the context, and the study when the reader ticks it), so this file imports
// nothing.

/** The topics, by the name a report gives, as the relay names them (feedback_relay.TOPICS). */
export const TOPICS = { algorithm: "A result", interface: "The page", general: "Anything else" };

/**
 * The word in an address that opens Feedback with a request written: ?request=supersaturated asks for a design the
 * library makes and the app does not. FEATURES.md links each such design this way.
 */
export const REQUEST_PARAM = "request";

/**
 * The message a request opens with, or null for a name that is not a design's as the library writes one: lower-case
 * letters and underscores, so an address can put no words of its own into a report.
 */
export function requestWords(design) {
  if (!/^[a-z][a-z_]{1,39}$/.test(design ?? "")) return null;
  return `Please add the ${design} design, which the process-improve library makes, to Factorial.`;
}

/** A message's length in characters: at least MESSAGE_MIN once its spaces are trimmed, and at most MESSAGE_MAX. */
export const MESSAGE_MIN = 10;
export const MESSAGE_MAX = 5000;

/** The longest reply address the relay takes. */
export const EMAIL_MAX = 254;

/** The most a screenshot may hold once decoded, and the most characters a study's packed text may run to. */
export const MAX_SCREENSHOT = 2 * 2 ** 20;
export const MAX_STUDY = 2 ** 18;

/**
 * What the page sends of itself with a report, as the relay takes it (feedback_relay.CONTEXT): each key with the most
 * characters its text may hold, or, for a list, the most texts it may hold and the most characters each.
 */
export const CONTEXT = {
  commit: 64,
  plotly_js: 40,
  tab: 40,
  model: 200,
  charts: [30, 200],
  stamp: [12, 400],
  errors: [5, 300],
  browser: 400,
  window: 40,
};

/** How a report names each of the context's texts, as the relay's email does; the stamp's rows name themselves. */
const CONTEXT_LABELS = {
  plotly_js: "Plotly.js",
  tab: "Tab on show",
  model: "Model",
  charts: "Charts on show",
  browser: "Browser",
  window: "Window",
};

/**
 * A screenshot: the most pixels it holds, the most it is enlarged, and the qualities of its JPEG, the best first.
 * 16 megapixels is as large as a canvas is in Safari on a phone. At that size and the best quality the app's page
 * made a JPEG of 0.9 to 1.3 MB (Nov 2026), within the 2 MB the relay takes. Twice the page's own size is as sharp
 * as a phone's screen shows it.
 */
export const MAX_PIXELS = 16_000_000;
export const MAX_SCALE = 2;
export const JPEG_QUALITIES = [0.8, 0.6, 0.4];

/** A JPEG as a data: URL, which is how a report carries its screenshot. */
const JPEG_URL = "data:image/jpeg;base64,";

/** Where a report is posted, and from which hosts: the app's own, and this machine, where the tests run it. */
export const RELAY = "/api/feedback";
const SITE = "factori.al";
const LOOPBACK = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

/** Control characters the relay refuses in any text, and the line breaks and tabs it takes only in the message. */
const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g;
const LINE_BREAKS = /[\t\n\r]+/g;

/** The characters of a text as the relay counts them: one for each code point, so an emoji counts once. */
export const characters = (text) => [...text].length;

/** A text cut to at most ``most`` characters, never through the middle of one. */
export function cut(text, most) {
  const chars = [...text];
  return chars.length > most ? chars.slice(0, most).join("") : text;
}

/** A text that UTF-8 can write: half of a surrogate pair, which a cut or a paste can leave, becomes U+FFFD. */
const wellFormed = (text) => String(text).toWellFormed?.() ?? String(text);

/** A text as the relay takes it on one line: its line breaks and tabs a space, and no control character. */
const oneLine = (text) => wellFormed(text).replace(LINE_BREAKS, " ").replace(CONTROL, "");

/** The message as the relay takes it: as the reader wrote it, less any control character a paste brought in. */
const cleanMessage = (text) => wellFormed(text).replace(CONTROL, "");

/** What stops a message from going, as a sentence; "" when it can go. */
export function messageProblem(message) {
  if (characters(message.trim()) < MESSAGE_MIN) return `Write at least ${MESSAGE_MIN} characters.`;
  if (characters(message) > MESSAGE_MAX) return `Write at most ${MESSAGE_MAX} characters.`;
  return "";
}

/** The count under the message box. */
export const messageCount = (message) => `${characters(message)} of ${MESSAGE_MAX} characters`;

/** One address and nothing else: a dot-atom name, an at sign, and a domain with a dot, as the relay reads one. */
const ADDRESS = /^[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$/;

/** What stops a reply address from going, as a sentence; "" for one that can go, or for none. */
export function emailProblem(email) {
  const address = email.trim();
  if (!address || (address.length <= EMAIL_MAX && ADDRESS.test(address))) return "";
  return "Give one email address, such as name@example.com, or leave the box empty.";
}

/** How many bytes a base64 text decodes to. */
export const decodedSize = (base64) =>
  Math.floor((base64.length * 3) / 4) - (base64.endsWith("==") ? 2 : base64.endsWith("=") ? 1 : 0);

/** What stops a screenshot from going with a report, as a sentence; "" when it can go. */
export function screenshotProblem(dataUrl) {
  if (!dataUrl.startsWith(JPEG_URL)) return "The browser made no JPEG of the tab, so the report goes without it.";
  if (decodedSize(dataUrl.slice(JPEG_URL.length)) > MAX_SCREENSHOT) {
    return `The screenshot is larger than ${MAX_SCREENSHOT / 2 ** 20} MB, so the report goes without it.`;
  }
  return "";
}

/** What stops a study from going with a report, as a sentence; "" when it can go. */
export function studyProblem(packed) {
  if (packed.length > MAX_STUDY) {
    return "Your study is too large to go with a report, so the report goes without it: its workbook, from [Run], can go by email.";
  }
  return /^[A-Za-z0-9_-]+$/.test(packed) ? "" : "Your study could not be packed, so the report goes without it.";
}

/**
 * The scale a screenshot of a box this size is taken at: MAX_SCALE, or less to hold it to MAX_PIXELS. The page is
 * drawn again at that scale, not copied from the screen, so its text is sharp at any scale.
 */
export const screenshotScale = (width, height) => Math.min(MAX_SCALE, Math.sqrt(MAX_PIXELS / (width * height)));

/**
 * A screenshot that fits a report: ``take`` makes one at a quality, and is asked for a lower quality while the one
 * it made is larger than the relay takes. The last is returned as it is, for screenshotProblem to refuse.
 */
export async function fittingScreenshot(take) {
  let shot = null;
  for (const quality of JPEG_QUALITIES) {
    shot = await take(quality);
    if (decodedSize(shot.slice(JPEG_URL.length)) <= MAX_SCREENSHOT) break;
  }
  return shot;
}

/** The Python errors a report carries, after one more: the last few, each cut to the length the relay takes. */
export function keepError(errors, error) {
  const [count, most] = CONTEXT.errors;
  return [...errors, cut(oneLine(error), most)].slice(-count);
}

/** The context as the relay takes it: only the keys it knows, each text cut to its length and each list to its count. */
export function fitContext(context = {}) {
  const fitted = {};
  for (const [key, limit] of Object.entries(CONTEXT)) {
    const value = context[key];
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(limit)) {
      const [count, most] = limit;
      fitted[key] = [value].flat().slice(0, count).map((item) => cut(oneLine(item), most));
    } else {
      fitted[key] = cut(oneLine(value), limit);
    }
  }
  return fitted;
}

/**
 * The context as lines of text, each labeled as the relay's email labels it: the stamp's rows, the errors, and
 * last the version of the app, which is the commit it was built from and the day of that commit.
 */
export function contextLines(context = {}) {
  const fitted = fitContext(context);
  const lines = [];
  for (const [key, label] of Object.entries(CONTEXT_LABELS)) {
    if (key in fitted) lines.push(`${label}: ${[fitted[key]].flat().join("; ")}`);
  }
  lines.push(...(fitted.stamp ?? []));
  const errors = fitted.errors ?? [];
  if (!errors.length) lines.push("Last Python errors: none");
  for (const error of errors) lines.push(`Python error: ${error}`);
  if ("commit" in fitted) lines.push(`Version: ${fitted.commit}`);
  return lines;
}

/**
 * The report the relay takes: the topic, the message, and only what the reader chose to send with it, a reply address,
 * a screenshot and the study, beside the page's context.
 */
export function buildReport({ topic, message, email = "", screenshot = null, study = null, context = {} }) {
  const report = { topic, message: cleanMessage(message) };
  if (email.trim()) report.email = email.trim();
  if (screenshot) report.screenshot = screenshot;
  if (study) report.study = study;
  report.context = fitContext(context);
  return report;
}

/**
 * What the dialog says will be sent, a line for each part of the report: every field it holds, and what it leaves out
 * of what it could hold. ``studied`` says the study goes, before it is packed for the report.
 */
export function sentLines({ topic, message, email = "", screenshot = null, studied = false, context = {} }) {
  const address = email.trim();
  const size = screenshot ? Math.ceil(decodedSize(screenshot.slice(JPEG_URL.length)) / 1024) : 0;
  return [
    `Topic: ${TOPICS[topic]}`,
    `Your message: ${characters(message.trim())} characters`,
    address ? `Your email address, for a reply and a receipt: ${address}` : "No email address: the maintainer cannot reply",
    screenshot ? `A screenshot of this tab: a JPEG of ${size} KB` : "No screenshot",
    studied ? "Your study, as a link that opens it with its results" : "Not your study",
    ...contextLines(context),
  ];
}

/**
 * Where the page posts a report from ``location``: the relay, on factori.al and on this machine; null anywhere else,
 * such as the copy on GitHub Pages or one a reader serves, so that nothing a reader sends reaches another server.
 */
export function relayUrl(location) {
  const { protocol, hostname } = location;
  if (protocol === "https:" && hostname === SITE) return RELAY;
  if ((protocol === "http:" || protocol === "https:") && LOOPBACK.has(hostname)) return RELAY;
  return null;
}

/** The repository's form for a new issue about Factorial, and the most characters a link may hold. */
export const ISSUES = "https://github.com/kgdunn/process-improve/issues/new";
export const ISSUE_TEMPLATE = "web_app.yml";
export const LINK_MAX = 8000;

/** Where the reader's own email of a report goes: the address the repository gives for reports (SECURITY.md). */
export const MAIL_TO = "Kevin.Dunn@learnche.org";

/** What a message or a context cut to fit in a link ends with. */
const CUT_NOTE = "\n[The rest did not fit in the link: copy the report to send all of it.]";

/** A link's query, each value encoded as a URI component. */
const query = (fields) => Object.entries(fields).map(([key, value]) => `${key}=${encodeURIComponent(value)}`).join("&");

/** ``text`` if ``fits`` it, else its longest start that fits once CUT_NOTE is added; "" when none does. */
function longest(text, fits) {
  if (fits(text)) return text;
  const chars = [...text];
  let [low, high] = [0, chars.length];
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (fits(`${chars.slice(0, mid).join("")}${CUT_NOTE}`)) low = mid;
    else high = mid - 1;
  }
  return low ? `${chars.slice(0, low).join("")}${CUT_NOTE}` : "";
}

/** The report as text, to copy into an email or an issue: its topic, its message, and what the page adds. */
export function reportText({ topic, message, context = {} }) {
  const lines = contextLines(context).map((line) => `  ${line}`);
  return [`Topic: ${TOPICS[topic]}`, "", message.trim(), "", "What the page sent with it:", ...lines].join("\n");
}

/**
 * A link to a new issue on GitHub with its form filled in from the report: a title, the topic, the message and what the
 * page adds. An issue is public, so the link holds neither the screenshot, nor the study, nor the reader's address. It
 * keeps under LINK_MAX characters: the context gives way first, to half of that, then the message.
 */
export function issueUrl({ topic, message, context = {} }) {
  const first = message.trim().split("\n")[0];
  const title = `[Factorial] ${TOPICS[topic]}: ${cut(first, 60)}${characters(first) > 60 ? "..." : ""}`;
  const link = (text, about) =>
    `${ISSUES}?${query({ template: ISSUE_TEMPLATE, title, topic: TOPICS[topic], message: text, context: about })}`;
  const about = longest(contextLines(context).join("\n"), (text) => link("", text).length <= LINK_MAX / 2);
  return link(longest(message.trim(), (text) => link(text, about).length <= LINK_MAX), about);
}

/** A mailto: link that opens the reader's own email of the report to the maintainer, under LINK_MAX characters. */
export function mailtoUrl({ topic, message, context = {} }) {
  const link = (text) => `mailto:${MAIL_TO}?${query({ subject: `[Factorial feedback: ${TOPICS[topic]}]`, body: text })}`;
  return link(longest(reportText({ topic, message, context }), (text) => link(text).length <= LINK_MAX));
}

/** How long a report may take to reach the relay and be answered, in milliseconds. */
const SEND_TIMEOUT = 30_000;

/** Why a report did not go, as the dialog says it: by the relay's answer, or with none (null) when it was never reached. */
export function failureWords(status) {
  if (status === null) return "The report could not be sent: the page could not reach factori.al.";
  if (status === 429) return "The report could not be sent: your network has sent as many reports as the site takes in an hour.";
  if (status === 413) return "The report could not be sent: it is larger than the site takes.";
  if (status >= 500) return "The report could not be sent: the site's mail relay is busy or not running.";
  return `The report could not be sent: the site refused it (HTTP ${status}).`;
}

/** A report's reference as the relay makes one: FB- and six characters of Crockford's base32, which has no I, L, O or U. */
const REFERENCE = /^FB-[0-9A-HJKMNP-TV-Z]{6}$/;

/**
 * What the dialog says once a report has gone: its reference, when the relay gave one, and the receipt, when one went to
 * the reader's ``email``.
 */
export function thanksWords({ reference = null, receipt = false, email = "" } = {}) {
  const named = typeof reference === "string" && REFERENCE.test(reference) ? ` ${reference}` : "";
  const words = [`Thank you: your report${named} is on its way to the maintainer.`];
  if (receipt === true && email) words.push(`A receipt is on its way to ${email}.`);
  return words.join(" ");
}

/** Post a report to the relay; resolve to whether it went, with its reference and whether a receipt went, or why not. */
async function post(url, report) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(report),
      signal: AbortSignal.timeout(SEND_TIMEOUT),
    });
    if (!res.ok) return { ok: false, why: failureWords(res.status) };
    const answer = await res.json().catch(() => ({}));
    return { ok: true, reference: answer?.reference ?? null, receipt: answer?.receipt === true };
  } catch {
    return { ok: false, why: failureWords(null) }; // offline, refused, or too slow
  }
}

/**
 * Whether a node of the page is drawn in the screenshot. A dialog is not, and nor is a <noscript>: with JavaScript on
 * its words are a text node of raw markup, which the browser never shows and a copy of the page drew (#1637).
 */
export const inScreenshot = (node) => node.nodeName !== "DIALOG" && node.nodeName !== "NOSCRIPT";

/**
 * A screenshot of ``root``, the page's main element, as a JPEG data: URL. modern-screenshot, imported only now, draws
 * the page through SVG's foreignObject, so the browser itself applies the page's CSS, color-mix() among it. What is not
 * on screen is left out (inScreenshot), the page's own background fills what is transparent, and the page is drawn whole, at twice its size or
 * as large as MAX_PIXELS allows. No font is fetched: the page's are the system's.
 */
async function takeScreenshot(root) {
  const { domToJpeg } = await import("./vendor/modern-screenshot.mjs");
  const { width, height } = root.getBoundingClientRect();
  const drawn = {
    scale: screenshotScale(width, height),
    backgroundColor: getComputedStyle(document.body).backgroundColor,
    filter: inScreenshot,
    font: false,
    timeout: 10_000,
  };
  return fittingScreenshot((quality) => domToJpeg(root, { ...drawn, quality }));
}

/** The dialog's form: built once, from fixed text, the first time a Feedback button is pressed. */
const FORM = `
<form class="feedback__form" novalidate>
  <div class="sheet__head">
    <h2 id="h-feedback">Feedback</h2>
    <button type="button" class="link" data-close aria-label="Close the feedback">✕</button>
  </div>
  <div data-part="write">
    <p class="hint">A problem with a result, a change you would like to the page, or anything else: it goes to the
      maintainer of Factorial.</p>
    <fieldset class="feedback__topics">
      <legend>Topic</legend>
      ${Object.entries(TOPICS)
        .map(([value, label]) => `<label class="check"><input type="radio" name="topic" value="${value}"> ${label}</label>`)
        .join("\n      ")}
    </fieldset>
    <label class="feedback__field">Your message
      <textarea id="feedback-message" name="message" rows="6" maxlength="${MESSAGE_MAX}"
        aria-describedby="feedback-count"></textarea></label>
    <p id="feedback-count" class="hint"></p>
    <label class="feedback__field">Your email address, if you would like a reply
      <input id="feedback-email" name="email" type="email" maxlength="${EMAIL_MAX}" autocomplete="email"
        spellcheck="false"></label>
    <div class="feedback__extras" data-part="extras">
      <label class="check"><input type="checkbox" id="feedback-screenshot" name="screenshot" checked> Include a
        screenshot of this tab</label>
      <p class="hint" data-note="shows"></p>
      <p class="hint" data-note="shot" role="status" hidden></p>
      <div id="feedback-shot-frame" class="feedback__shot-frame">
        <img id="feedback-shot" class="feedback__shot" alt="The screenshot that goes with the report" hidden>
      </div>
      <button type="button" id="feedback-shot-look" class="link" aria-expanded="false"
        aria-controls="feedback-shot-frame" hidden>Look at it closely</button>
      <label class="check"><input type="checkbox" id="feedback-study" name="study"> Include my study, so the result
        can be reproduced</label>
      <p class="hint" data-note="study"></p>
    </div>
    <details class="feedback__sent"><summary>What will be sent</summary><ul id="feedback-sent"></ul></details>
    <p class="hint" data-note="status" role="status" hidden></p>
    <p class="actions">
      <button type="submit" id="feedback-send" class="primary">Send</button>
      <button type="button" class="link" data-close>Cancel</button>
    </p>
    <div class="feedback__fallback" data-part="fallback" hidden>
      <p data-note="why"></p>
      <ul class="feedback__ways">
        <li><a id="feedback-issue" target="_blank" rel="noopener">Open a new issue on GitHub</a>, filled in with your
          message and what the page adds. An issue is public, so it holds neither the screenshot, nor your study, nor
          your address.</li>
        <li><button type="button" class="link" id="feedback-copy">Copy the report</button>, to paste into an email
          or an issue.</li>
        <li><a id="feedback-mail">Email it to the maintainer</a> from your own mail program.</li>
      </ul>
      <textarea id="feedback-copied" rows="6" readonly aria-label="The report, to copy" hidden></textarea>
    </div>
  </div>
  <div data-part="sent" hidden>
    <p data-note="thanks" role="status"></p>
    <p class="actions"><button type="button" class="primary" data-close>Close</button></p>
  </div>
</form>`;

/** Why a copy of Factorial at any other address than factori.al offers only the other ways to send a report. */
const MIRROR = "This copy of Factorial is not at factori.al, so it sends no report itself.";

/** What the box under the study's checkbox says, with a study on the page and without one. */
const STUDY_NOTE = "It goes as a link that opens your study, with its results, in Factorial.";
const NO_STUDY = "There is no run sheet yet, so there is no study to send.";

/**
 * Make the Feedback dialog, and open it from every button with a ``data-feedback`` attribute, on the topic that names
 * (Anything else when it names none). The page lends it ``context()``, which resolves to what the page sends of itself (the
 * keys of CONTEXT), ``study()``, which resolves to the study's packed text, and ``hasStudy()``, whether there is one.
 * A page with stages lends ``writeSentence(node, text)``, which writes a sentence with each stage it names, "[Run]",
 * as a link to it: a press on one closes the dialog, so the stage is in sight. Without it the name is plain text.
 * ``shows`` is what of the reader's the page has on screen, which the screenshot's box names. Returns ``open(topic)``.
 */
export function installFeedback({ context, study = null, hasStudy = () => false, writeSentence = null, shows = "your study's data" }) {
  let dialog = null;
  let form = null;
  let about = {}; // the page's context, as it was when the dialog opened
  let shot = null; // the screenshot's data: URL, once taken and fit to go
  let taking = null; // the screenshot being taken: a promise, replaced by a newer one, and null once it is done
  let sending = false;
  const relay = relayUrl(location);

  const field = (name) => form.elements[name];
  const part = (name) => dialog.querySelector(`[data-part="${name}"]`);
  const note = (name) => dialog.querySelector(`[data-note="${name}"]`);
  const topic = () => field("topic").value || "general";

  /** Say what is happening, or what is wrong, under the form; "" says nothing. */
  function say(text, problem = false) {
    note("status").textContent = text;
    note("status").classList.toggle("error", problem);
    note("status").hidden = !text;
  }

  /** The count under the message, and the list of what will be sent, as the form now stands. */
  function render() {
    dialog.querySelector("#feedback-count").textContent = messageCount(field("message").value);
    const lines = sentLines({
      topic: topic(),
      message: field("message").value,
      email: field("email").value,
      screenshot: field("screenshot").checked ? shot : null,
      studied: field("study").checked,
      context: about,
    });
    dialog.querySelector("#feedback-sent").replaceChildren(
      ...lines.map((line) => Object.assign(document.createElement("li"), { textContent: line })),
    );
    const words = { topic: topic(), message: field("message").value, context: about };
    dialog.querySelector("#feedback-issue").href = issueUrl(words);
    dialog.querySelector("#feedback-mail").href = mailtoUrl(words);
  }

  /** Offer the other ways to send the report, after saying why it does not go from here. */
  function fallBack(why) {
    note("why").textContent = `${why} Send it one of these ways instead:`;
    part("fallback").hidden = false;
  }

  /** Copy the report as text; where the browser will not, show it in a box, selected, to copy by hand. */
  async function copy() {
    const box = dialog.querySelector("#feedback-copied");
    box.value = reportText({ topic: topic(), message: field("message").value, context: about });
    try {
      await navigator.clipboard.writeText(box.value);
      box.hidden = true;
      say("The report is copied: paste it into an email or an issue.");
    } catch {
      box.hidden = false;
      box.select();
      say("The browser would not copy the report: it is selected in the box below, to copy by hand.");
    }
  }

  /**
   * Show the screenshot at the form's full width, in a frame to scroll, or small again. Small, a long page is a
   * narrow strip no one can read, and a reader who cannot see what a screenshot shows is right not to send it.
   */
  function lookClosely(closely) {
    const frame = dialog.querySelector("#feedback-shot-frame");
    const look = dialog.querySelector("#feedback-shot-look");
    frame.classList.toggle("large", closely);
    look.setAttribute("aria-expanded", String(closely));
    look.textContent = closely ? "Make it small again" : "Look at it closely";
    // The frame scrolls when it is large: the keyboard reaches it then, and it has a name.
    if (closely) Object.assign(frame, { tabIndex: 0, role: "group", ariaLabel: "The screenshot, at full width" });
    else for (const name of ["tabindex", "role", "aria-label"]) frame.removeAttribute(name);
  }

  /** Show the screenshot under its box, and say what is happening to it; "" says nothing. */
  function showShot(text = "") {
    const image = dialog.querySelector("#feedback-shot");
    if (shot) image.src = shot;
    else image.removeAttribute("src");
    image.hidden = !shot;
    dialog.querySelector("#feedback-shot-look").hidden = !shot;
    lookClosely(false); // a new screenshot, or none, starts small
    note("shot").textContent = text;
    note("shot").hidden = !text;
  }

  /** Take the screenshot of the page and show it; or say why there is none, and the report goes without it. */
  function capture() {
    shot = null;
    showShot("Taking the screenshot...");
    const mine = takeScreenshot(document.querySelector("main")).then(
      (dataUrl) => ({ dataUrl, why: screenshotProblem(dataUrl) }),
      () => ({ dataUrl: null, why: "The screenshot could not be taken, so the report goes without it." }),
    );
    taking = mine;
    mine.then(({ dataUrl, why }) => {
      if (taking !== mine) return; // unticked, or taken again, meanwhile
      taking = null;
      shot = why ? null : dataUrl;
      showShot(why);
      render();
    });
  }

  function build() {
    dialog = document.createElement("dialog");
    dialog.id = "feedback-dialog";
    dialog.className = "sheet feedback";
    dialog.setAttribute("aria-labelledby", "h-feedback");
    dialog.innerHTML = FORM;
    document.body.append(dialog);
    form = dialog.querySelector("form");
    note("shows").textContent = `The screenshot shows what is on screen, including ${shows}.`;
    form.addEventListener("input", () => {
      say("");
      render();
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      send();
    });
    // The screenshot is looked at closely by its button, or by a press on the picture itself.
    const closely = () => lookClosely(dialog.querySelector("#feedback-shot-look").getAttribute("aria-expanded") !== "true");
    dialog.querySelector("#feedback-shot-look").addEventListener("click", closely);
    dialog.querySelector("#feedback-shot").addEventListener("click", closely);
    field("screenshot").addEventListener("change", () => {
      if (field("screenshot").checked) {
        capture();
        return;
      }
      taking = null;
      shot = null;
      showShot();
    });
    if (!study) {
      // A page with no study of its own (the concept map) does not offer one.
      field("study").closest("label").hidden = true;
      note("study").hidden = true;
    }
    dialog.querySelector("#feedback-copy").onclick = copy;
    for (const button of dialog.querySelectorAll("[data-close]")) button.onclick = () => dialog.close();
    dialog.addEventListener("click", (event) => {
      if (event.target.closest("[data-go]")) dialog.close(); // the page goes to the stage: the dialog makes way
    });
    if (!relay) {
      // Nothing goes from here: no screenshot to take, no study to pack, and no address to keep out of a public issue.
      part("extras").hidden = true;
      field("email").closest("label").hidden = true;
      dialog.querySelector("#feedback-send").hidden = true;
    }
  }

  /**
   * Open the dialog on ``chosen``, a topic; a message written before and not sent is kept. ``words`` are a message to
   * start from, which a message already written is not replaced by.
   */
  async function open(chosen, words = null) {
    if (!dialog) build();
    if (!part("sent").hidden) {
      part("sent").hidden = true;
      part("write").hidden = false;
    }
    field("topic").value = chosen in TOPICS ? chosen : "general";
    if (words && !field("message").value.trim()) field("message").value = words;
    part("fallback").hidden = true;
    dialog.querySelector("#feedback-copied").hidden = true;
    if (!relay) fallBack(MIRROR);
    const can = hasStudy();
    field("study").disabled = !can;
    if (!can) field("study").checked = false;
    note("study").textContent = can ? STUDY_NOTE : NO_STUDY;
    say("");
    about = {};
    render();
    if (!dialog.open) dialog.showModal();
    field("message").focus();
    if (relay && field("screenshot").checked) capture();
    about = (await Promise.resolve().then(context).catch(() => null)) ?? {};
    render();
  }

  /** Send the report: check it, add the study if the reader asked for it, and post it. */
  async function send() {
    if (sending) return;
    const problem = messageProblem(field("message").value) || emailProblem(field("email").value);
    if (problem) {
      say(problem, true);
      field(messageProblem(field("message").value) ? "message" : "email").focus();
      return;
    }
    sending = true;
    dialog.querySelector("#feedback-send").disabled = true;
    while (taking) {
      say("Waiting for the screenshot...");
      await taking;
    }
    say("Sending...");
    const left = []; // what the reader asked for that cannot go, as sentences
    let packed = null;
    if (field("study").checked) {
      packed = await Promise.resolve().then(study).catch(() => null);
      const why = packed ? studyProblem(packed) : "Your study could not be packed, so the report goes without it.";
      if (why) {
        left.push(why);
        packed = null;
      }
    }
    const report = buildReport({
      topic: topic(),
      message: field("message").value,
      email: field("email").value,
      screenshot: field("screenshot").checked ? shot : null,
      study: packed,
      context: about,
    });
    const sent = relay ? await post(relay, report) : { ok: false, why: MIRROR };
    sending = false;
    dialog.querySelector("#feedback-send").disabled = false;
    say("");
    if (!sent.ok) {
      fallBack(sent.why);
      return;
    }
    part("fallback").hidden = true;
    field("message").value = "";
    field("study").checked = false;
    field("screenshot").checked = true;
    shot = null;
    showShot();
    const thanks = [thanksWords({ ...sent, email: report.email }), ...left].join(" ");
    if (writeSentence) writeSentence(note("thanks"), thanks);
    else note("thanks").textContent = thanks.replace(/\[(Design|Run|Learn|Next)\]/g, "$1");
    part("write").hidden = true;
    part("sent").hidden = false;
    render();
  }

  document.addEventListener("click", (event) => {
    const opener = event.target.closest?.("[data-feedback]");
    if (opener && !dialog?.contains(opener)) open(opener.dataset.feedback);
  });
  return { open };
}
