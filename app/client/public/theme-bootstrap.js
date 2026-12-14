(() => {
  // Pre-paint only: the saved preference is applied once settings load from the backend.
  let resolved = 'light';
  try {
    if (window.matchMedia?.('(prefers-color-scheme: dark)').matches) resolved = 'dark';
  } catch {
    // Keep the light default.
  }

  document.documentElement.dataset.theme = resolved;
  document.documentElement.style.colorScheme = resolved;
  document.getElementById('theme-color-meta')?.setAttribute(
    'content',
    resolved === 'dark' ? '#101419' : '#e9eef6',
  );
})();
