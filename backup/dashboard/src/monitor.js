import axios from 'axios';

const protocol = window.location.protocol;
const hostname = window.location.hostname;
const fallbackPort = 4456; // Match MONITOR_PORT from .env
const configuredApiUrl = (import.meta.env.VITE_MONITOR_API_URL || '').trim();
const configuredPort = (import.meta.env.VITE_MONITOR_PORT || '').trim();
const API_URL = configuredApiUrl || `${protocol}//${hostname}:${configuredPort || fallbackPort}`;

console.log('Monitor Service API URL:', API_URL);

export const monitorService = {
    getStatus: async () => {
        try {
            const response = await axios.get(`${API_URL}/status`);
            return { online: true, data: response.data };
        } catch (error) {
            console.error("Monitor offline", error);
            return { online: false, data: null };
        }
    },

    getHistory: async () => {
        try {
            const response = await axios.get(`${API_URL}/history`);
            return response.data;
        } catch (error) {
            return [];
        }
    },

    // --- AI Render Engine ---
    getAiRenderStatus: async () => {
        try {
            const response = await axios.get(`${API_URL}/ai-render-status-merged`);
            return { online: true, data: response.data };
        } catch (error) {
            console.error("AI Render status fetch failed", error);
            return { online: false, data: null };
        }
    },

    getAiRenderJobStatus: async (jobId) => {
        try {
            const response = await axios.get(`${API_URL}/ai-render/job-status/${jobId}`);
            return response.data;
        } catch (error) {
            console.error("AI Render job status fetch failed", error);
            return null;
        }
    },

    // Authenticate with Dashboard
    login: async (username, password) => {
        try {
            const response = await axios.post(`${API_URL}/dashboard/login`, { username, password });
            return response.data;
        } catch (error) {
            throw new Error(error.response?.data?.detail || "Login failed");
        }
    },

    // Download Job Artifacts
    downloadJob: (jobId) => {
        window.open(`${API_URL}/download-job/${jobId}`, '_blank');
    },

    // Download AI Suggestion Report
    downloadReport: () => {
        window.open(`${API_URL}/suggestion-report`, '_blank');
    },

    // Mock function to trigger a test job from UI (with Auth)
    queueJob: async (type, requestBody) => {
        const params = new URLSearchParams({
            ProjectId: requestBody.project_id,
            Id: requestBody.gallery_id,
            UserId: requestBody.user_id
        });

        // This key matches the Production Key expected by monitor_server.py (via DB auth)
        // In a real app, this should come from user login session/token!
        const headers = {
            "X-API-Key": "ea3b4b686f072dcdd9b5b32db3f892201bed6cc0373005fbc0ff30d1fc249225"
        };

        if (type === 'video') {
            return axios.post(`${API_URL}/generate-4k-video/?${params.toString()}`, requestBody.payload, { headers });
        } else {
            return axios.post(`${API_URL}/generate-4k-render/?${params.toString()}`, requestBody.payload, { headers });
        }
    }
};
