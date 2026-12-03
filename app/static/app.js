(() => {
  "use strict";

  const API_ENDPOINT = "/api/v1/work-descriptions";

  const departmentInput = document.getElementById("department");
  const roleInput = document.getElementById("role");
  const experienceInput = document.getElementById("experience");
  const contentInput = document.getElementById("content");
  const actionSelect = document.getElementById("actionSelect");
  const targetSelect = document.getElementById("targetSelect");
  const customRow = document.getElementById("customRow");
  const customInput = document.getElementById("customInstructions");
  const generateBtn = document.getElementById("generateBtn");
  const natureTextarea = document.getElementById("natureOfWork");
  const scopeTextarea = document.getElementById("scopeOfWork");
  const statusBox = document.getElementById("statusBox");
  const copyButtons = document.querySelectorAll("[data-copy]");

  let isBusy = false;

  function syncCustomInstructionsVisibility() {
    const isCustom = actionSelect.value === "custom_instructions";
    customRow.hidden = !isCustom;
  }

  function showStatus(kind, message) {
    statusBox.className = `status-box ${kind}`;
    statusBox.textContent = message;
    statusBox.hidden = false;
  }

  function clearStatus() {
    statusBox.hidden = true;
    statusBox.textContent = "";
  }

  function setBusy(busy) {
    isBusy = busy;
    generateBtn.disabled = busy;
    generateBtn.textContent = busy ? "Generating..." : "Generate";
  }

  function buildPayload() {
    const action = actionSelect.value;
    return {
      action,
      target_field: targetSelect.value,
      job_details: {
        department: departmentInput.value.trim() || null,
        role: roleInput.value.trim() || null,
        experience: experienceInput.value.trim() || null,
        content: contentInput.value.trim() || null,
      },
      existing_content: {
        nature_of_work: natureTextarea.value.trim() || null,
        scope_of_work: scopeTextarea.value.trim() || null,
      },
      custom_instructions:
        action === "custom_instructions" ? customInput.value.trim() || null : null,
    };
  }

  function validatePayload(payload) {
    const details = payload.job_details;
    if (!details.department && !details.role && !details.content) {
      return "Please enter a Department or Role.";
    }
    if (payload.action === "regenerate" && payload.target_field === "both") {
      return "Select either Nature of Work or Scope of Work in the Field dropdown to regenerate.";
    }
    if (payload.action === "elaborate" || payload.action === "improve") {
      const needNature =
        payload.target_field === "nature_of_work" || payload.target_field === "both";
      const needScope =
        payload.target_field === "scope_of_work" || payload.target_field === "both";
      if (needNature && !payload.existing_content.nature_of_work) {
        return "Generate or enter Nature of Work first.";
      }
      if (needScope && !payload.existing_content.scope_of_work) {
        return "Generate or enter Scope of Work first.";
      }
    }
    if (
      payload.action === "custom_instructions" &&
      (!payload.custom_instructions || payload.custom_instructions.length < 3)
    ) {
      return "Enter custom instructions first.";
    }
    return null;
  }

  async function handleGenerateClick() {
    if (isBusy) {
      return;
    }

    clearStatus();
    const payload = buildPayload();
    const errorMsg = validatePayload(payload);
    if (errorMsg) {
      showStatus("error", errorMsg);
      return;
    }

    setBusy(true);
    try {
      const response = await fetch(API_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json().catch(() => null);
      if (!response.ok) {
        const detail = (data && (data.detail || data.error)) || "Request failed.";
        showStatus("error", detail);
        return;
      }

      if (data.status === "needs_more_info") {
        showStatus("info", data.message);
        return;
      }

      if (data.target_field === "both" || data.target_field === "nature_of_work") {
        natureTextarea.value = data.nature_of_work || "";
      }
      if (data.target_field === "both" || data.target_field === "scope_of_work") {
        scopeTextarea.value = data.scope_of_work || "";
      }
      showStatus("info", data.message);
    } catch {
      showStatus("error", "Unable to reach server.");
    } finally {
      setBusy(false);
    }
  }

  // Only toggle UI visibility on dropdown change; never call API automatically.
  actionSelect.addEventListener("change", syncCustomInstructionsVisibility);
  generateBtn.addEventListener("click", handleGenerateClick);

  copyButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target || !target.value.trim()) {
        return;
      }
      try {
        await navigator.clipboard.writeText(target.value);
        const old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = old;
        }, 1000);
      } catch {
        // Ignore clipboard errors in restricted environments.
      }
    });
  });

  syncCustomInstructionsVisibility();
})();
