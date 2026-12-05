// Strings live in locales/en.json. The page is in English only, as the model reads and writes
// English only; the strings stay out of the code all the same.
import en from "./locales/en.json";

export type Key = keyof typeof en;
type Dict = Record<string, string>;

const LANG = "en";
// Keys and the URL parameter of the language selector the page once had: cleared on load.
const STALE_KEYS = ["poucet.lang", "poucet.lang.choice"];

/** Fills every `data-i18n*` element of the page and drops what the old language selector left. */
export function applyStrings(): void {
  for (const k of STALE_KEYS) localStorage.removeItem(k);
  const url = new URL(location.href);
  if (url.searchParams.has("lang")) {
    url.searchParams.delete("lang");
    history.replaceState(history.state, "", url);
  }
  document.documentElement.lang = LANG;
  document.title = t("title");
  for (const el of document.querySelectorAll<HTMLElement>("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n as Key);
  }
  for (const el of document.querySelectorAll<HTMLElement>("[data-i18n-placeholder]")) {
    el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder as Key));
  }
  for (const el of document.querySelectorAll<HTMLElement>("[data-i18n-label]")) {
    el.setAttribute("aria-label", t(el.dataset.i18nLabel as Key));
  }
}

/** The string of `key`, with `{name}` placeholders filled. */
export function t(key: Key, params: Record<string, string | number> = {}): string {
  const s = (en as Dict)[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k: string) => (k in params ? String(params[k]) : `{${k}}`));
}

export function formatNumber(x: number, digits = 2): string {
  return new Intl.NumberFormat(LANG, { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(x);
}

export function formatBytes(n: number): string {
  const units = ["B", "kB", "MB", "GB"];
  let i = 0;
  let x = n;
  while (x >= 1000 && i < units.length - 1) {
    x /= 1000;
    i++;
  }
  return `${new Intl.NumberFormat(LANG, { maximumFractionDigits: i ? 1 : 0 }).format(x)} ${units[i]}`;
}

export function formatDuration(seconds: number): string {
  if (seconds < 120) return t("duration.moment");
  if (seconds < 7200) return t("duration.minutes", { n: Math.round(seconds / 60) });
  if (seconds < 2 * 86400) return t("duration.hours", { n: Math.round(seconds / 3600) });
  return t("duration.days", { n: Math.round(seconds / 86400) });
}
