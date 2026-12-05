(() => {
  "use strict";

  const API_ENDPOINT = "/api/v1/work-descriptions";

  const departmentInput = document.getElementById("department");
  const designationInput = document.getElementById("designation");
  const actionSelect = document.getElementById("actionSelect");
  const targetSelect = document.getElementById("targetSelect");
  const addInfoSelect = document.getElementById("addInfoSelect");
  const additionalInfoRow = document.getElementById("additionalInfoRow");
  const additionalInfoInput = document.getElementById("additionalInformation");
  const generateBtn = document.getElementById("generateBtn");
  const natureTextarea = document.getElementById("natureOfWork");
  const scopeTextarea = document.getElementById("scopeOfWork");
  const statusBox = document.getElementById("statusBox");
  const copyButtons = document.querySelectorAll("[data-copy]");

  let isBusy = false;

  function syncAdditionalInfoVisibility() {
    const isOtherRole =
      departmentInput.value.trim().toLowerCase() === "other" ||
      designationInput.value.trim().toLowerCase() === "other";
    const needsExtraBox =
      addInfoSelect.value !== "none" ||
      actionSelect.value === "custom_instructions" ||
      isOtherRole;
    additionalInfoRow.hidden = !needsExtraBox;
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
    const addInfoTo = addInfoSelect.value;
    const useExtraInfo = !additionalInfoRow.hidden;

    return {
      action,
      target_field: targetSelect.value,
      add_info_to: addInfoTo,
      job_details: {
        department: departmentInput.value.trim() || null,
        designation: designationInput.value.trim() || null,
      },
      existing_content: {
        nature_of_work: natureTextarea.value.trim() || null,
        scope_of_work: scopeTextarea.value.trim() || null,
      },
      additional_information: useExtraInfo
        ? additionalInfoInput.value.trim() || null
        : null,
    };
  }

  function validatePayload(payload) {
    const details = payload.job_details;
    const hasExisting = Boolean(
      payload.existing_content.nature_of_work || payload.existing_content.scope_of_work
    );
    if (
      !details.department &&
      !details.designation &&
      !payload.additional_information &&
      !hasExisting
    ) {
      return "Please enter a Department or Designation.";
    }
    if (payload.add_info_to !== "none") {
      if (!payload.additional_information || payload.additional_information.length < 3) {
        return "Enter the additional information to add or modify.";
      }
      return null;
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
      (!payload.additional_information || payload.additional_information.length < 3)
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

      if (data.status === "needs_more_info" || data.status === "out_of_scope") {
        showStatus(data.status === "out_of_scope" ? "error" : "info", data.message);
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

  // Only toggle input visibility on dropdown/Other changes; API runs strictly on Generate click.
  departmentInput.addEventListener("input", syncAdditionalInfoVisibility);
  designationInput.addEventListener("input", syncAdditionalInfoVisibility);
  actionSelect.addEventListener("change", syncAdditionalInfoVisibility);
  addInfoSelect.addEventListener("change", syncAdditionalInfoVisibility);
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

  syncAdditionalInfoVisibility();
})();
