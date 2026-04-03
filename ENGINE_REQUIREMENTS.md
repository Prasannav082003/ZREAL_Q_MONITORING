---
name: Engine Requirements
description: Specifications for the Render Engine API to support advanced monitoring features.
---

# Render Engine API Requirements

To support granular monitoring, step tracking, and detailed error reporting in the Monitor Dashboard, the Render Engine Service (running on the A5000 server) must implement the following API specifications.

## 1. Monitor Polling Strategy (Adaptive)

The Monitoring System has been updated to be less aggressive. It will now poll based on the following schedule:
*   **Idle (No Active Job)**: Every 30 seconds.
*   **Busy (Job Running)**: Every 5 seconds.

## 2. GET /engine-status Recommended Implementation (Cached)

The `/engine-status` endpoint should be extremely lightweight. It should NOT query the GPU or filesystem on every request. Instead, it should return a cached status from memory.

**Recommended Python Implementation (Pseudocode):**

```python
# In your Engine Server
CURRENT_STATUS = {
    "is_busy": False,
    "last_updated": time.time(),
    "active_job": None
}

# Update this ONLY when job state changes
def update_status(job_id, step, progress):
    CURRENT_STATUS["is_busy"] = True
    CURRENT_STATUS["active_job"] = {
        "id": job_id,
        "step": step,
        "progress": progress
    }

@app.get("/engine-status")
def get_status():
    # Returns from memory (O(1)) - Safe for frequent polling
    return current_status
```

## 3. Required JSON Response Structure

The Monitor expects the following structure from the `/engine-status` endpoint:

```json
{
  "is_busy": true,
  "active_job": {
    "id": "uuid-string",
    "project_id": 309,
    "gallery_id": 301,
    "status": "PROCESSING",
    "step": "Transformation complete!",
    "progress": 100,
    "message": "Step-specific detail message",
    "started_at": "07:53:28",
    "type": "convert_day"
  }
}
```

### Field Definitions:
- **`step`**: This is displayed in the "Progress / Step" column. Use clear descriptions like "Loading Assets", "Rendering Frames", or "Transformation complete!".
- **`progress`**: Numeric value 0-100.
- **`project_id` & `gallery_id`**: Used for the "Project info" column (`P: 309 G: 301`).
- **`type`**: The internal job type (e.g., `convert_day`, `convert_night`, `video`).

## 4. Lifecycle Updates
The engine should update the `step` and `progress` fields frequently throughout the render cycle to provide real-time feedback to the dashboard.
