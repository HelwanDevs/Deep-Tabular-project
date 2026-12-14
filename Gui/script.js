const form = document.getElementById("features");
const seedSelect = document.getElementById("seed");
const predictButton = document.getElementById("predict");

let models = ["base", "v2_compact"];

function updateStatus(message) {
  document.getElementById("status").textContent = message;
}

async function predict() {
  predictButton.disabled = true;
  updateStatus("Loading models...");

  try {
    const values = {};
    const formData = new FormData(form);

    formData.forEach(function (value, name) {
      values[name] = Number(value);
    });

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        seed: Number(seedSelect.value),
        values: values,
      }),
    });
    const result = (await res.json()).result;

    console.log("Prediction result:", result);
    for (let model of models) {
      document.getElementById(model + "-result-label").textContent =
        result[model].label;
      document.getElementById(model + "-result-probability").textContent =
        (result[model].p1 * 100).toFixed(2) + "%";
    }

    updateStatus(result.status || "Inference completed");
  } catch (error) {
    updateStatus(error.message);
    alert("Prediction failed: " + error.message);
  }

  predictButton.disabled = false;
}

function updateBinaryButtons(group) {
  const input = group.querySelector('input[type="hidden"]');
  const buttons = group.querySelectorAll("button");

  for (const button of buttons) {
    const isSelected = button.value === input.value;
    button.classList.toggle("selected", isSelected);
    button.setAttribute("aria-pressed", isSelected);
  }
}

form.addEventListener("click", function (event) {
  const button = event.target.closest(".button-group button");

  if (!button) {
    return;
  }

  const group = button.closest(".button-group");
  const input = group.querySelector('input[type="hidden"]');
  input.value = button.value;
  updateBinaryButtons(group);
});

predictButton.addEventListener("click", predict);

document.getElementById("reset").addEventListener("click", function () {
  form.reset();

  const groups = document.querySelectorAll(".button-group");
  for (const group of groups) {
    updateBinaryButtons(group);
  }

  for (let model of models) {
    document.getElementById(model + "-result-label").textContent = "—";
    document.getElementById(model + "-result-probability").textContent = "—";
  }
  updateStatus("Values reset");
});
