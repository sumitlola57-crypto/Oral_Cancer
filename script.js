// ---- User accounts ----
let authToken = localStorage.getItem("sentry_token");
let authMode = "login";
const authOverlay = document.getElementById("authOverlay");
const authHeaders = () => ({ "Authorization": "Bearer " + authToken });

function setLoggedIn(name){
  document.getElementById("userName").textContent = "hi, " + name;
  document.getElementById("userChip").classList.add("active");
  authOverlay.classList.add("hidden");
}
function setAuthMode(m){
  authMode = m;
  document.getElementById("tabLogin").classList.toggle("active", m === "login");
  document.getElementById("tabRegister").classList.toggle("active", m === "register");
  document.getElementById("nameField").style.display = m === "register" ? "block" : "none";
  document.getElementById("authSubmit").textContent = m === "register" ? "Create account" : "Log in";
}
document.getElementById("tabLogin").addEventListener("click", () => setAuthMode("login"));
document.getElementById("tabRegister").addEventListener("click", () => setAuthMode("register"));

document.getElementById("authSubmit").addEventListener("click", async () => {
  const errBox = document.getElementById("authError");
  errBox.classList.remove("active");
  const payload = {
    email: document.getElementById("authEmail").value.trim(),
    password: document.getElementById("authPassword").value
  };
  if (authMode === "register") payload.name = document.getElementById("authName").value.trim();
  try {
    const res = await fetch(API_BASE + (authMode === "register" ? "/register" : "/login"), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    });
    if (!res.ok) { const e = await res.json().catch(() => ({})); throw new Error(e.detail || "Authentication failed."); }
    const d = await res.json();
    authToken = d.token;
    localStorage.setItem("sentry_token", d.token);
    setLoggedIn(d.name);
  } catch (e) {
    errBox.textContent = e.message;
    errBox.classList.add("active");
  }
});
document.getElementById("authPassword").addEventListener("keydown", e => { if (e.key === "Enter") document.getElementById("authSubmit").click(); });

document.getElementById("guestBtn").addEventListener("click", () => {
  localStorage.setItem("sentry_guest", "1");
  authOverlay.classList.add("hidden");
});

document.getElementById("logoutBtn").addEventListener("click", () => {
  localStorage.removeItem("sentry_token");
  localStorage.removeItem("sentry_guest");
  authToken = null;
  document.getElementById("userChip").classList.remove("active");
  document.getElementById("historyCard").classList.remove("active");
  setAuthMode("login");
  authOverlay.classList.remove("hidden");
});

// Boot: validate saved token, respect guest choice, else show auth
(function bootAuth(){
  if (authToken) {
    fetch(API_BASE + "/me", { headers: authHeaders() })
      .then(r => r.ok ? r.json() : Promise.reject())
      .then(u => setLoggedIn(u.name))
      .catch(() => { localStorage.removeItem("sentry_token"); authToken = null; authOverlay.classList.remove("hidden"); });
  } else if (localStorage.getItem("sentry_guest") !== "1") {
    authOverlay.classList.remove("hidden");
  }
})();

// Save + show screening history for logged-in users
function saveToHistory(data){
  if (!authToken) return;
  fetch(API_BASE + "/history", {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({
      overall_risk_level: data.overall_risk_level,
      overall_risk_score: data.overall_risk_score,
      image_class: data.image_prediction.predicted_class
    })
  })
  .then(() => fetch(API_BASE + "/history", { headers: authHeaders() }))
  .then(r => r.json())
  .then(rows => {
    document.getElementById("historyList").innerHTML = rows.map(r =>
      `<div class="history-item"><span>${String(r.created_at).replace("T"," ").slice(0,16)}</span><span>${Number(r.overall_risk_score).toFixed(2)} · ${String(r.overall_risk_level).toUpperCase()}</span></div>`
    ).join("");
    document.getElementById("historyCard").classList.add("active");
  })
  .catch(() => {});
}