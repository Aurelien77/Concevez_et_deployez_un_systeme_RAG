const API_URL = "http://localhost:8000/ask";

const form = document.getElementById("chatForm");
const input = document.getElementById("questionInput");
const chatWindow = document.getElementById("chatWindow");
const sendBtn = document.getElementById("sendBtn");
const statusEl = document.getElementById("status");

function addMessage(text, isUser = false) {
  const msg = document.createElement("div");
  msg.className = `message ${isUser ? "user" : "bot"}`;

  msg.innerHTML = `
    <div class="avatar">${isUser ? "Vous" : "AI"}</div>
    <div class="bubble">${text.replace(/\n/g, "<br>")}</div>
  `;

  chatWindow.appendChild(msg);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function setLoading(loading) {
  sendBtn.disabled = loading;
  input.disabled = loading;
  statusEl.textContent = loading ? "● Génération..." : "● Connecté";
  statusEl.style.color = loading ? "#ffaa00" : "#00ff9d";
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  addMessage(question, true);
  input.value = "";
  setLoading(true);

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    if (!res.ok) throw new Error("Erreur API");

    const data = await res.json();
    addMessage(data.reponse || "Aucune réponse.");
  } catch (err) {
    addMessage("Erreur de connexion à l'API. Vérifiez que le serveur est lancé.");
    console.error(err);
  } finally {
    setLoading(false);
    input.focus();
  }
});

// Focus au chargement
input.focus();
