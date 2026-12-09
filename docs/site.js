const copyButton = document.querySelector("[data-copy-button]");
const citation = document.getElementById("bibtex");
const copyStatus = document.getElementById("copy-status");
const isZh = document.documentElement.lang.startsWith("zh");
const labels = isZh
  ? {
      copied: "已复制 BibTeX。",
      copiedBtn: "已复制",
      selected: "已选中 BibTeX，请复制选中的内容。",
      selectedBtn: "已选中",
      idle: "复制 BibTeX",
    }
  : {
      copied: "BibTeX copied.",
      copiedBtn: "Copied",
      selected: "BibTeX selected. Copy the selection to use it.",
      selectedBtn: "BibTeX selected",
      idle: "Copy BibTeX",
    };
let resetLabel;

// The citation section is currently commented out of the page, so the copy
// button is absent. Guarding here keeps the console clean and leaves the script
// working unchanged once the section is restored
if (copyButton) {
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copyStatus.textContent = labels.copied;
    copyButton.textContent = labels.copiedBtn;
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = labels.selected;
    copyButton.textContent = labels.selectedBtn;
  }
  window.clearTimeout(resetLabel);
  resetLabel = window.setTimeout(() => { copyButton.textContent = labels.idle; }, 2500);
});
copyButton.hidden = false;
}
