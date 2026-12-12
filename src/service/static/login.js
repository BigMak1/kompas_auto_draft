const form = document.getElementById('login-form');
const usernameInput = document.getElementById('username');
const passwordInput = document.getElementById('password');
const nextInput = document.getElementById('next-input');
const toggleBtn = document.getElementById('toggle-pwd-btn');
const errorBox = document.getElementById('login-error');
const submitBtn = document.getElementById('login-submit');

const params = new URLSearchParams(window.location.search);
const requestedNext = params.get('next');
if (requestedNext && requestedNext.startsWith('/') && !requestedNext.startsWith('//')) {
  nextInput.value = requestedNext;
}

toggleBtn.addEventListener('click', () => {
  const showing = passwordInput.type === 'text';
  passwordInput.type = showing ? 'password' : 'text';
  toggleBtn.setAttribute('aria-pressed', String(!showing));
  toggleBtn.textContent = showing ? 'Показать' : 'Скрыть';
  toggleBtn.setAttribute('aria-label', showing ? 'Показать пароль' : 'Скрыть пароль');
});

for (const input of [usernameInput, passwordInput]) {
  input.addEventListener('input', () => {
    errorBox.hidden = true;
    errorBox.textContent = '';
  });
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  errorBox.textContent = '';
  submitBtn.disabled = true;

  try {
    const resp = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      credentials: 'same-origin',
      body: JSON.stringify({
        username: usernameInput.value.trim(),
        password: passwordInput.value,
        next: nextInput.value || '/',
      }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = (data.detail && data.detail.message) || `Ошибка входа (HTTP ${resp.status})`;
      errorBox.textContent = msg;
      errorBox.hidden = false;
      passwordInput.focus();
      return;
    }
    window.location.assign(data.next || '/');
  } catch (err) {
    errorBox.textContent = `Сбой соединения с сервером: ${err.message}`;
    errorBox.hidden = false;
  } finally {
    submitBtn.disabled = false;
  }
});
