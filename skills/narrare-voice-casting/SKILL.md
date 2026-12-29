---
name: narrare-voice-casting
description: Prepare or refresh a Stage 4 character voice casting draft for a Narrare project with a published Stage 0–3 Script. Use only on an explicit request to run this skill by project ID.
---

# Narrare Voice Casting

Start only when the Owner explicitly asks to run this skill for a project. Use the project ID and the Narrare repository root, with `data/interim/<project-id>` as the default project directory. Keep Stage 0–3 publication and full-book synthesis as separate operations.

1. Verify that the project's published `agentic_script.json` belongs to the requested project and passed Stage 0–3 validation. Use the published Script as the sole narrative input. Read the current casting, Qwen inventory, and Owner voice profiles. [Casting workflow](references/casting-workflow.md)
2. Gather evidence for each character's gender, speaking age, personality and temperament from the published Novel-to-Script output. Identify actual and plausible conversational pairs between different characters. Keep evidence and uncertainty in the casting artifacts.
3. Match each character and age slot against available voice profiles. Exclude this project's narrator voice and enforce different voices for conversational pairs. Respect known character gender and the Owner profile’s casting restrictions and preferences. For characters whose gender is open in the story, prefer a voice that improves whole-book casting balance. Balance projected dialogue character counts across eligible voices for non-lead roles, and reserve lead voices for leads whenever feasible. Leave a slot pending when no eligible choice exists.
4. Preserve saved selections. Record proposed defaults and unresolved reasons, then verify the draft against the Script, inventory and constraints. Hand off the verified proposal, pending rows and conflicts for the Owner's review in Characters. The existing **Save voice assignments** control is the intended cast-wide confirmation. [Draft and review contract](references/casting-workflow.md#draft-and-review)

Report the draft path, counts for proposed, retained and pending slots, and any limitation of the installed WebApp's review flow. Keep the original source, published Script, saved casting and audio takes intact while preparing a draft.
