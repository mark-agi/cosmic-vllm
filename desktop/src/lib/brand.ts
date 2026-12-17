// The update API and installed data paths retain their pre-rename identifiers.
export const isChinese = typeof navigator !== "undefined" && /^zh(?:-|$)/i.test(navigator.language);
export const factoryName = isChinese ? "奇点工厂" : "Cosmic Factory";
