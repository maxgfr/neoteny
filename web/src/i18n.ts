// Strings live in locales/<lang>.json; English is the source language and the fallback.
import en from "./locales/en.json";
import fr from "./locales/fr.json";

export type Key = keyof typeof en;
type Dict = Record<string, string>;

const LOCALES: Record<string, Dict> = { en, fr };
export const LANGUAGES = Object.keys(LOCALES);
// Only an explicit choice in the language selector is stored. The key changed when English became
// the default for everyone: older versions wrote the browser's language under `poucet.lang` on
// every visit, so that value cannot tell a choice from a default and is dropped.
const STORAGE_KEY = "poucet.lang.choice";
const LEGACY_KEY = "poucet.lang";

let lang = "en";

/** English unless the visitor asked for another language: `?lang=` in the URL or a choice stored by
 * the selector. The browser's language does not decide. */
export function initialLanguage(): string {
  localStorage.removeItem(LEGACY_KEY);
  const url = new URLSearchParams(location.search).get("lang");
  const saved = localStorage.getItem(STORAGE_KEY);
  for (const c of [url, saved]) if (c && c in LOCALES) return c;
  return "en";
}

/** Switches the page to `l`; `remember` stores it as the visitor's explicit choice. */
export function setLanguage(l: string, remember = false): void {
  lang = l in LOCALES ? l : "en";
  if (remember) localStorage.setItem(STORAGE_KEY, lang);
  document.documentElement.lang = lang;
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

export function language(): string {
  return lang;
}

/** The string of `key` in the current language, with `{name}` placeholders filled. */
export function t(key: Key, params: Record<string, string | number> = {}): string {
  const s = LOCALES[lang]?.[key] ?? (en as Dict)[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k: string) => (k in params ? String(params[k]) : `{${k}}`));
}

export function formatNumber(x: number, digits = 2): string {
  return new Intl.NumberFormat(lang, { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(x);
}

export function formatBytes(n: number): string {
  const units = lang === "fr" ? ["o", "ko", "Mo", "Go"] : ["B", "kB", "MB", "GB"];
  let i = 0;
  let x = n;
  while (x >= 1000 && i < units.length - 1) {
    x /= 1000;
    i++;
  }
  return `${new Intl.NumberFormat(lang, { maximumFractionDigits: i ? 1 : 0 }).format(x)} ${units[i]}`;
}

export function formatDuration(seconds: number): string {
  if (seconds < 120) return t("duration.moment");
  if (seconds < 7200) return t("duration.minutes", { n: Math.round(seconds / 60) });
  if (seconds < 2 * 86400) return t("duration.hours", { n: Math.round(seconds / 3600) });
  return t("duration.days", { n: Math.round(seconds / 86400) });
}
