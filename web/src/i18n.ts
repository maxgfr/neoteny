// Strings live in locales/<lang>.json; English is the source language and the fallback.
import en from "./locales/en.json";
import fr from "./locales/fr.json";

export type Key = keyof typeof en;
type Dict = Record<string, string>;

const LOCALES: Record<string, Dict> = { en, fr };
export const LANGUAGES = Object.keys(LOCALES);
const STORAGE_KEY = "poucet.lang";

let lang = "en";

export function initialLanguage(): string {
  const url = new URLSearchParams(location.search).get("lang");
  const saved = localStorage.getItem(STORAGE_KEY);
  const nav = (navigator.language || "en").slice(0, 2).toLowerCase();
  for (const c of [url, saved, nav]) if (c && c in LOCALES) return c;
  return "en";
}

export function setLanguage(l: string): void {
  lang = l in LOCALES ? l : "en";
  localStorage.setItem(STORAGE_KEY, lang);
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
