// Sample Claims for Quick Testing
const EXAMPLES = {
  bn_bank: {
    text: "ব্রেকিং নিউজ! আগামীকাল থেকে সারা দেশে সমস্ত ব্যাংক অ্যাকাউন্ট বন্ধ করে দেওয়া হবে! এখনই এই মেসেজটি সবাইকে শেয়ার করুন।"
  },
  bn_health: {
    text: "সকালে খালি পেটে গরম জলে লেবু ও লবণ মিশিয়ে খেলে যেকোনো ভাইরাস বা ক্যান্সার ২৪ ঘণ্টায় সেরে যায়! ডাক্তাররা এই গোপন তথ্য লুকিয়ে রাখেন।"
  },
  hi_isro: {
    text: "भारतीय अंतरिक्ष अनुसंधान संगठन (ISRO) ने श्रीहरिकोटा से अपने पृथ्वी अवलोकन उपग्रह का सफल प्रक्षेपण किया।"
  },
  en_govt: {
    text: "URGENT!! Government is distributing FREE laptops to all students who register on this WhatsApp link before tonight!!"
  }
};

const API_URL = "https://satyacheck-multilingual.onrender.com/predict";
const claimInput = document.getElementById("claimInput");
const langIndicator = document.getElementById("langIndicator");

// Detect Language Automatically
function detectScript(text) {
  if (!text.trim()) return "Auto-Detect";
  const bn = (text.match(/[\u0980-\u09FF]/g) || []).length;
  const hi = (text.match(/[\u0900-\u097F]/g) || []).length;
  const en = (text.match(/[a-zA-Z]/g) || []).length;

  if (bn >= hi && bn > en * 0.3) return "Bengali (বাংলা)";
  if (hi > bn && hi > en * 0.3) return "Hindi (हिन्दी)";
  return "English";
}

claimInput.addEventListener("input", () => {
  langIndicator.textContent = "Language: " + detectScript(claimInput.value);
});

// Fill Example Text
function fillExample(key) {
  const item = EXAMPLES[key];
  if (!item) return;
  claimInput.value = item.text;
  langIndicator.textContent = "Language: " + detectScript(item.text);
  verifyClaim();
}

// Reset UI
function resetAll() {
  claimInput.value = "";
  langIndicator.textContent = "Language: Auto-Detect";
  document.getElementById("resultCard").classList.add("hidden");
}

// Render Verification Result to UI
function renderResult(res) {
  const statusHeader = document.getElementById("statusHeader");
  statusHeader.className = "status-header " + (res.isFake ? "fake" : "real");

  document.getElementById("statusIcon").textContent = res.isFake ? "✕" : "✓";
  document.getElementById("verdictHeading").textContent = res.isFake
    ? "FAKE / MISINFORMATION"
    : "VERIFIED / REAL INFORMATION";
  document.getElementById("certaintyValue").textContent = res.certainty;

  document.getElementById("inlineVerdict").textContent = res.isFake ? "Fake" : "Real";
  document.getElementById("explanationText").textContent = res.explanation;
  document.getElementById("authorityName").textContent = res.authority;
  document.getElementById("verifyDate").textContent = res.date;
  document.getElementById("claimCategory").textContent = res.category;
  document.getElementById("sourceNote").textContent = res.sourceNote;
}

// Main Verification Trigger (Connected to Live Neuro-Symbolic Backend)
async function verifyClaim() {
  const text = claimInput.value.trim();
  if (!text) {
    alert("Please paste or type a message first.");
    return;
  }

  const loadingBox = document.getElementById("loadingBox");
  const resultCard = document.getElementById("resultCard");

  resultCard.classList.add("hidden");
  loadingBox.classList.remove("hidden");

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ text: text })
    });

    if (!response.ok) {
      throw new Error(`Server responded with status ${response.status}`);
    }

    const res = await response.json();
    loadingBox.classList.add("hidden");
    resultCard.classList.remove("hidden");
    renderResult(res);

  } catch (error) {
    console.error("Backend connection error:", error);
    loadingBox.classList.add("hidden");
    alert(
      "Could not reach the Render backend server.\n" +
      "If the server was asleep on the free tier, please wait 30 seconds and click Verify again."
    );
  }
}