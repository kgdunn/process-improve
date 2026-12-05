// web/feedback.js: the report the Feedback dialog sends, what it may hold, and where it may go.

import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  CONTEXT,
  ISSUES,
  LINK_MAX,
  MAIL_TO,
  JPEG_QUALITIES,
  MAX_PIXELS,
  MAX_SCALE,
  MAX_SCREENSHOT,
  MAX_STUDY,
  MESSAGE_MAX,
  RELAY,
  TOPICS,
  buildReport,
  characters,
  contextLines,
  cut,
  decodedSize,
  emailProblem,
  failureWords,
  fitContext,
  fittingScreenshot,
  inScreenshot,
  issueUrl,
  keepError,
  mailtoUrl,
  messageCount,
  messageProblem,
  relayUrl,
  reportText,
  MESSAGE_MIN,
  REQUEST_PARAM,
  requestWords,
  screenshotProblem,
  screenshotScale,
  sentLines,
  studyProblem,
  thanksWords,
} from "../../../web/feedback.js";

const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, ...Array(100).fill(0), 0xff, 0xd9]);
const SHOT = `data:image/jpeg;base64,${JPEG.toString("base64")}`;
const CONTEXT_SENT = {
  commit: "9f3827d1c0ffee",
  plotly_js: "3.1.0",
  tab: "Learn",
  model: "As designed",
  charts: ["Coefficients", "Response surface"],
  stamp: ["Made: 2026-10-18 21:04 UTC", "Fingerprint (SHA-256): 5e2a"],
  errors: ["api_analyze_runs: Python stopped with LinAlgError: Singular matrix"],
  browser: "Mozilla/5.0 (X11; Linux x86_64)",
  window: "1280 x 900",
};
const MESSAGE = "The contour plot shows a ridge, and the summary calls it a maximum.";

describe("the report", () => {
  test("holds the topic, the message and the context, and only what the reader chose to add", () => {
    const report = buildReport({ topic: "algorithm", message: MESSAGE, context: CONTEXT_SENT });
    assert.deepEqual(Object.keys(report), ["topic", "message", "context"]);
    assert.deepEqual(report.context, CONTEXT_SENT);
    const whole = buildReport({ topic: "general", message: MESSAGE, email: " reader@example.com ", screenshot: SHOT, study: "jZJN" });
    assert.deepEqual(Object.keys(whole), ["topic", "message", "email", "screenshot", "study", "context"]);
    assert.equal(whole.email, "reader@example.com", "the address without the spaces around it");
  });

  test("keeps the message's line breaks, and drops a control character the relay would refuse", () => {
    const { message } = buildReport({ topic: "general", message: "Line one\r\nline two\tand\u0000 three\u000c." });
    assert.equal(message, "Line one\r\nline two\tand three.");
    assert.equal(buildReport({ topic: "general", message: "half a pair \ud83d." }).message, "half a pair �.");
  });

  test("names each topic as the relay does", () => {
    assert.deepEqual(TOPICS, { algorithm: "A result", interface: "The page", general: "Anything else" });
  });
});

describe("a request for a design the app does not make", () => {
  test("is written for the reader to send, in a sentence long enough to go", () => {
    const words = requestWords("supersaturated");
    assert.equal(words, "Please add the supersaturated design, which the process-improve library makes, to Factorial.");
    assert.ok(words.length >= MESSAGE_MIN);
    assert.equal(messageProblem(words), "");
    assert.equal(REQUEST_PARAM, "request");
  });

  test("takes a design's name as the library writes one, and no other words from an address", () => {
    for (const name of ["omars_ilp", "e_optimal", "latin_hypercube", "maxpro"]) assert.ok(requestWords(name), name);
    for (const not of [null, "", "x", "Supersaturated", "a design", "<b>", "9lives", "a".repeat(41), "see https://x.test"]) {
      assert.equal(requestWords(not), null, String(not));
    }
  });
});

describe("the message", () => {
  test("has at least ten characters once trimmed, and at most five thousand", () => {
    assert.equal(messageProblem("Ten chars!"), "");
    assert.equal(messageProblem("    short    "), "Write at least 10 characters.");
    assert.equal(messageProblem("x".repeat(MESSAGE_MAX)), "");
    assert.equal(messageProblem("x".repeat(MESSAGE_MAX + 1)), "Write at most 5000 characters.");
  });

  test("counts an emoji once, as the relay does", () => {
    const smiles = "😀".repeat(10);
    assert.equal(smiles.length, 20, "JavaScript counts its halves");
    assert.equal(characters(smiles), 10);
    assert.equal(messageProblem(smiles), "");
    assert.equal(messageCount(smiles), "10 of 5000 characters");
    assert.equal(cut("ab😀cd", 3), "ab😀", "never through the middle of a character");
  });
});

describe("the reply address", () => {
  test("is one address, or none", () => {
    for (const address of ["", "   ", "reader@example.com", " first.last+tag@sub.example.co.uk ", "o'brien@example.ie"]) {
      assert.equal(emailProblem(address), "", address);
    }
  });

  test("is refused when it is not one address the relay would take", () => {
    const refused = [
      "reader",
      "reader@localhost",
      "Reader <reader@example.com>",
      "one@example.com, two@example.com",
      "reader@example.com\nBcc: victim@example.com",
      "réader@example.com",
      ".reader@example.com",
      "reader.@example.com",
      "re..ader@example.com",
      "reader@[127.0.0.1]",
      `${"r".repeat(250)}@example.com`,
    ];
    for (const address of refused) {
      assert.equal(emailProblem(address), "Give one email address, such as name@example.com, or leave the box empty.", address);
    }
  });
});

describe("the screenshot", () => {
  test("is a JPEG of at most 2 MB, as a data: URL", () => {
    assert.equal(screenshotProblem(SHOT), "");
    assert.match(screenshotProblem("data:image/png;base64,iVBORw0KGgo="), /no JPEG of the tab/);
    const large = `data:image/jpeg;base64,${"A".repeat(Math.ceil((MAX_SCREENSHOT * 4) / 3) + 4)}`;
    assert.equal(screenshotProblem(large), "The screenshot is larger than 2 MB, so the report goes without it.");
  });

  test("is measured as the bytes its base64 decodes to", () => {
    for (const n of [0, 1, 2, 3, 100, 101, 102]) {
      const base64 = Buffer.alloc(n, 7).toString("base64");
      assert.equal(decodedSize(base64), n, base64);
    }
  });

  test("leaves out a dialog and a <noscript>, whose words with JavaScript on are raw markup", () => {
    assert.equal(inScreenshot({ nodeName: "NOSCRIPT" }), false);
    assert.equal(inScreenshot({ nodeName: "DIALOG" }), false);
    for (const nodeName of ["MAIN", "DIV", "P", "#text"]) assert.equal(inScreenshot({ nodeName }), true, nodeName);
  });

  test("is drawn at twice the page's size, or smaller to hold 16 megapixels", () => {
    assert.deepEqual([MAX_PIXELS, MAX_SCALE], [16_000_000, 2]);
    assert.equal(screenshotScale(1280, 900), 2);
    assert.equal(screenshotScale(390, 844), 2, "a phone's screen");
    const scale = screenshotScale(1280, 8000);
    assert.ok(scale > 1 && scale < 2, "a long page is still drawn larger than it is");
    assert.ok(Math.abs(1280 * scale * 8000 * scale - MAX_PIXELS) < 1, "the long pane at 16 MP, its shape kept");
    assert.ok(screenshotScale(390, 60_000) < 1, "and only a very long one is drawn smaller");
  });

  test("is taken again at a lower quality while it is larger than the relay takes", async () => {
    const jpeg = (bytes) => `data:image/jpeg;base64,${"A".repeat(Math.ceil((bytes * 4) / 3))}`;
    const asked = [];
    const sizes = { 0.8: MAX_SCREENSHOT + 1000, 0.6: MAX_SCREENSHOT - 1000, 0.4: 1000 };
    const take = async (quality) => {
      asked.push(quality);
      return jpeg(sizes[quality]);
    };
    const shot = await fittingScreenshot(take);
    assert.deepEqual(asked, [0.8, 0.6], "the best quality first, and no further once one fits");
    assert.equal(screenshotProblem(shot), "");

    asked.length = 0;
    assert.equal(screenshotProblem(await fittingScreenshot(async (quality) => (asked.push(quality), jpeg(100)))), "");
    assert.deepEqual(asked, [0.8], "a screenshot that fits is taken once");

    asked.length = 0;
    const large = await fittingScreenshot(async (quality) => (asked.push(quality), jpeg(MAX_SCREENSHOT + 1000)));
    assert.deepEqual(asked, JPEG_QUALITIES, "each quality is tried");
    assert.match(screenshotProblem(large), /larger than 2 MB/, "and one still too large goes unsent, with why");
  });
});

describe("the study", () => {
  test("goes as a link packs it, if it is not too large", () => {
    assert.equal(studyProblem("jZJNbsIwEIX-v4rU3wLfYxRk1_"), "");
    assert.match(studyProblem("a".repeat(MAX_STUDY + 1)), /too large to go with a report/);
    assert.match(studyProblem("not packed!"), /could not be packed/);
  });
});

describe("the context", () => {
  test("holds only the keys the relay knows, each cut to what it takes", () => {
    const { tab: _tab, ...rest } = CONTEXT_SENT;
    assert.deepEqual(fitContext({ ...CONTEXT_SENT, cookie: "x", tab: "" }), rest, "a key it does not know, and an empty text, left out");
    const fitted = fitContext({ browser: "b".repeat(500), charts: Array(40).fill("Chart"), errors: ["e".repeat(400)] });
    assert.equal(fitted.browser.length, CONTEXT.browser);
    assert.equal(fitted.charts.length, CONTEXT.charts[0]);
    assert.equal(fitted.errors[0].length, CONTEXT.errors[1]);
  });

  test("puts each text on one line, with no control character", () => {
    assert.deepEqual(fitContext({ model: "As designed\n\tor\u0007 not", charts: "Coefficients" }), {
      model: "As designed or not",
      charts: ["Coefficients"],
    });
  });

  test("keeps the last five Python errors, each cut to 300 characters", () => {
    let errors = [];
    for (let n = 1; n <= 7; n += 1) errors = keepError(errors, `api_plots: error ${n}`);
    assert.deepEqual(errors, [3, 4, 5, 6, 7].map((n) => `api_plots: error ${n}`));
    assert.equal(keepError([], `api_plots: ${"x".repeat(400)}\nTraceback`)[0].length, 300);
  });

  test("reads as the relay's email lists it", () => {
    assert.deepEqual(contextLines(CONTEXT_SENT), [
      "Plotly.js: 3.1.0",
      "Tab on show: Learn",
      "Model: As designed",
      "Charts on show: Coefficients; Response surface",
      "Browser: Mozilla/5.0 (X11; Linux x86_64)",
      "Window: 1280 x 900",
      "Made: 2026-10-18 21:04 UTC",
      "Fingerprint (SHA-256): 5e2a",
      "Python error: api_analyze_runs: Python stopped with LinAlgError: Singular matrix",
      "Version: 9f3827d1c0ffee",
    ]);
    assert.deepEqual(contextLines({ tab: "Design" }), ["Tab on show: Design", "Last Python errors: none"]);
    assert.equal(contextLines({ commit: "9f3827d, 13 November 2026" }).at(-1), "Version: 9f3827d, 13 November 2026");
  });
});

describe("what the dialog says will be sent", () => {
  test("names every part of the report, and what it leaves out", () => {
    const all = sentLines({ topic: "algorithm", message: ` ${MESSAGE} `, email: "reader@example.com", screenshot: SHOT, studied: true });
    assert.deepEqual(all, [
      "Topic: A result",
      `Your message: ${MESSAGE.length} characters`,
      "Your email address, for a reply and a receipt: reader@example.com",
      "A screenshot of this tab: a JPEG of 1 KB",
      "Your study, as a link that opens it with its results",
      "Last Python errors: none",
    ]);
    const none = sentLines({ topic: "general", message: MESSAGE, context: { tab: "Run" } });
    assert.deepEqual(none.slice(2), [
      "No email address: the maintainer cannot reply",
      "No screenshot",
      "Not your study",
      "Tab on show: Run",
      "Last Python errors: none",
    ]);
  });
});

describe("what the dialog says once a report has gone", () => {
  test("its reference, and the receipt when one went to the reader's address", () => {
    assert.equal(
      thanksWords({ reference: "FB-7K3Q2M", receipt: true, email: "reader@example.com" }),
      "Thank you: your report FB-7K3Q2M is on its way to the maintainer. A receipt is on its way to reader@example.com.",
    );
    assert.equal(
      thanksWords({ reference: "FB-7K3Q2M", receipt: false, email: "reader@example.com" }),
      "Thank you: your report FB-7K3Q2M is on its way to the maintainer.",
      "no receipt went: the address had one today, or it could not go",
    );
    assert.equal(thanksWords({ reference: "FB-7K3Q2M", receipt: true }), "Thank you: your report FB-7K3Q2M is on its way to the maintainer.");
  });

  test("no reference but one as the relay makes it", () => {
    for (const reference of [null, undefined, "", "FB-7K3Q2", "FB-7K3Q2MX", "FB-7K3QIL", "fb-7k3q2m", "<b>FB-7K3Q2M</b>", 42]) {
      assert.equal(thanksWords({ reference }), "Thank you: your report is on its way to the maintainer.", String(reference));
    }
    assert.equal(thanksWords(), "Thank you: your report is on its way to the maintainer.");
  });
});

describe("where a report goes", () => {
  test("to the relay from factori.al, and from this machine for the tests", () => {
    for (const address of ["https://factori.al/", "https://factori.al/?example=worked", "http://127.0.0.1:8000/", "http://localhost:5173/", "http://[::1]:8000/"]) {
      assert.equal(relayUrl(new URL(address)), RELAY, address);
    }
    assert.equal(RELAY, "/api/feedback");
  });

  test("nowhere from a copy at any other address, so a reader's screenshot reaches no other server", () => {
    const copies = [
      "http://factori.al/",
      "https://www.factori.al/",
      "https://factori.al.example.com/",
      "https://kgdunn.github.io/process-improve/app/",
      "https://doe.example.com/",
      "file:///home/reader/site/index.html",
    ];
    for (const address of copies) assert.equal(relayUrl(new URL(address)), null, address);
  });
});

describe("the other ways to send a report", () => {
  const report = { topic: "algorithm", message: `  ${MESSAGE}\nWith a second line.  `, context: CONTEXT_SENT };

  test("an issue's link fills in the form's title, topic, message and context, and holds nothing else", () => {
    const link = new URL(issueUrl(report));
    assert.equal(`${link.origin}${link.pathname}`, ISSUES);
    assert.deepEqual([...link.searchParams.keys()], ["template", "title", "topic", "message", "context"]);
    assert.equal(link.searchParams.get("template"), "web_app.yml");
    assert.equal(link.searchParams.get("title"), `[Factorial] A result: ${MESSAGE.slice(0, 60)}...`);
    assert.equal(link.searchParams.get("topic"), "A result");
    assert.equal(link.searchParams.get("message"), `${MESSAGE}\nWith a second line.`);
    assert.equal(link.searchParams.get("context"), contextLines(CONTEXT_SENT).join("\n"));
    assert.ok(!issueUrl({ ...report, message: "Short title" }).includes("..."), "a short first line whole");
  });

  test("an issue's link and an email's stay under the length a browser and a mail program take", () => {
    const long = { ...report, message: "é and a space ".repeat(800), context: { ...CONTEXT_SENT, stamp: Array(12).fill("s".repeat(400)) } };
    for (const make of [issueUrl, mailtoUrl]) {
      const link = make(long);
      assert.ok(link.length <= LINK_MAX, `${link.length}`);
      assert.match(decodeURIComponent(link), /The rest did not fit in the link: copy the report to send all of it\./);
    }
    const message = new URL(issueUrl(long)).searchParams.get("message");
    assert.ok(message.length > 1000, "the message keeps what the context leaves");
  });

  test("an email goes to the maintainer, with the report as its text", () => {
    const link = mailtoUrl(report);
    assert.ok(link.startsWith(`mailto:${MAIL_TO}?subject=`));
    const params = new URLSearchParams(link.slice(link.indexOf("?") + 1));
    assert.equal(params.get("subject"), "[Factorial feedback: A result]");
    assert.equal(params.get("body"), reportText(report));
  });

  test("the copy is the topic, the message and the context, as text", () => {
    assert.equal(
      reportText({ topic: "general", message: " Hello, maintainer. ", context: { tab: "Run" } }),
      "Topic: Anything else\n\nHello, maintainer.\n\nWhat the page sent with it:\n  Tab on show: Run\n  Last Python errors: none",
    );
  });

  test("says why a report did not go, by the relay's answer", () => {
    assert.match(failureWords(429), /your network has sent as many reports as the site takes in an hour/);
    assert.match(failureWords(503), /the site's mail relay is busy or not running/);
    assert.match(failureWords(502), /busy or not running/, "Caddy, with no relay to pass the report to");
    assert.match(failureWords(413), /larger than the site takes/);
    assert.equal(failureWords(403), "The report could not be sent: the site refused it (HTTP 403).");
    assert.equal(failureWords(null), "The report could not be sent: the page could not reach factori.al.");
  });
});
