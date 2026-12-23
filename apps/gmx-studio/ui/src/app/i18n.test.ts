// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import { catalogues, languages, translate } from "./i18n";

describe("the catalogues", () => {
  it("says the same things in every language", () => {
    const keys = Object.keys(catalogues.en).sort();
    expect(keys.length).toBeGreaterThan(40);
    for (const language of languages) {
      expect(Object.keys(catalogues[language]).sort()).toEqual(keys);
      for (const key of keys) {
        expect(catalogues[language][key as keyof typeof catalogues.en]).toBeTruthy();
      }
    }
  });

  it("keeps the values a message names", () => {
    for (const language of languages) {
      for (const [key, text] of Object.entries(catalogues[language])) {
        const names = [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
        const english = [...catalogues.en[key as keyof typeof catalogues.en].matchAll(/\{(\w+)\}/g)]
          .map((m) => m[1])
          .sort();
        expect(names, `${language}: ${key}`).toEqual(english);
      }
    }
  });

  it("puts values into a message", () => {
    expect(translate("en", "job.parent", { id: 7 })).toContain("7");
    expect(translate("zh", "job.parent", { id: 7 })).toContain("7");
  });

  it("leaves a name it was not given as it stands", () => {
    expect(translate("en", "job.parent")).toContain("{id}");
  });
});
