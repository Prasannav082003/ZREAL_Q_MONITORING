import React, { useEffect, useState } from 'react';
import { monitorService } from './monitor';
import Login from './Login';
import './index.css';

function App() {
  // CONFIRM NEW CODE LOADED
  useEffect(() => {
    console.log("V4.0 - AI Render Integration LOADED");
  }, []);

  const [isAuthenticated, setIsAuthenticated] = useState(localStorage.getItem('dashboard_auth') === 'true');
  const [status, setStatus] = useState(null);
  const [online, setOnline] = useState(false);
  const [history, setHistory] = useState([]);
  const [lastUpdated, setLastUpdated] = useState(new Date());
  const [filterStatus, setFilterStatus] = useState('ALL');
  const [selectedJob, setSelectedJob] = useState(null);
  const [showServerDetails, setShowServerDetails] = useState(false);

  // --- AI Render State ---
  const [aiRenderData, setAiRenderData] = useState(null);
  const [showAiRender, setShowAiRender] = useState(true); // Toggle flag
  const [selectedAiJob, setSelectedAiJob] = useState(null);

  const fetchData = async () => {
    if (!isAuthenticated) return;
    try {
      const statusRes = await monitorService.getStatus();
      setOnline(statusRes.online);
      if (statusRes.online) {
        setStatus(statusRes.data);
        const hist = await monitorService.getHistory();
        setHistory([...hist].reverse());
      }
      // Always fetch AI render status
      const aiRes = await monitorService.getAiRenderStatus();
      if (aiRes.online && aiRes.data) {
        setAiRenderData(aiRes.data);
      }
    } catch (e) {
      setOnline(false);
    }
    setLastUpdated(new Date());
  };

  useEffect(() => {
    if (isAuthenticated) {
      fetchData();
      const interval = setInterval(fetchData, 5000);
      return () => clearInterval(interval);
    }
  }, [isAuthenticated]);

  const handleLogin = () => {
    localStorage.setItem('dashboard_auth', 'true');
    setIsAuthenticated(true);
  };

  if (!isAuthenticated) {
    return <Login onLogin={handleLogin} />;
  }

  // --- Filtering Logic ---
  const allJobs = [];

  // Include Active Jobs (Array now)
  if (status?.active_jobs && Array.isArray(status.active_jobs)) {
    status.active_jobs.forEach(aj => {
      allJobs.push({ ...aj, status: 'PROCESSING' });
    });
  } else if (status?.active_job) {
    // Fallback for old API just in case
    allJobs.push({ ...status.active_job, status: 'PROCESSING' });
  }

  // Include Queued Jobs from Status
  if (status?.queued_jobs) {
    status.queued_jobs.forEach(qj => {
      allJobs.push({ ...qj, status: 'QUEUED' });
    });
  }

  if (history) {
    history.forEach(j => {
      // Avoid duplicates with active or queued jobs
      // Check if job ID exists in active_jobs list
      const isActive = status?.active_jobs?.some(aj => aj.id === j.id);
      const isQueued = status?.queued_jobs?.some(q => q.id === j.id);

      if (!isActive && !isQueued) {
        allJobs.push(j);
      }
    });
  }

  const filteredJobs = allJobs.filter(job => {
    // ONLY show 4K Unreal render jobs (image/video) in the bottom table
    const normalizedType = (job.type || '').toLowerCase();
    const isUnrealType = normalizedType === 'image' || 
                         normalizedType === 'video' ||
                         normalizedType === '4k_render';
    
    if (!isUnrealType) return false;
    
    if (filterStatus === 'ALL') return true;
    const s = (job.status || '').toLowerCase();
    if (filterStatus === 'QUEUED') return s === 'queued' || s === 'waiting_for_engine' || s === 'forwarded';
    if (filterStatus === 'PROCESSING') return s === 'processing';
    if (filterStatus === 'COMPLETED') return s === 'completed';
    if (filterStatus === 'FAILED') return s === 'failed';
    return true;
  });

  // --- AI Render Job Filtering ---
  const aiJobs = aiRenderData?.jobs || [];
  
  // Combine live AI jobs with historical ones for a complete view
  const combinedAiJobs = [...aiJobs];
  if (history) {
    history.forEach(hj => {
      if (hj.type && (hj.type.includes('ai') || hj.type.includes('chatgpt') || hj.type.includes('sd_'))) {
        // Only add if not already in live jobs
        if (!combinedAiJobs.some(lj => lj.job_id === hj.id || lj.id === hj.id)) {
          combinedAiJobs.push({
            ...hj,
            job_id: hj.id,
            display_type: hj.type
          });
        }
      }
    });
  }

  const filterAiByGlobalStatus = (jobs) => {
    if (filterStatus === 'ALL') return jobs;
    return jobs.filter(job => {
      const s = (job.status || '').toLowerCase();
      if (filterStatus === 'QUEUED') return s === 'queued' || s === 'waiting_for_engine' || s === 'forwarded';
      if (filterStatus === 'PROCESSING') return s === 'processing';
      if (filterStatus === 'COMPLETED') return s === 'completed';
      if (filterStatus === 'FAILED') return s === 'failed';
      return true;
    });
  };

  const premiumAiJobs = filterAiByGlobalStatus(combinedAiJobs.filter(j => j.is_premium));
  const standardAiJobs = filterAiByGlobalStatus(combinedAiJobs.filter(j => !j.is_premium));

  const aiQueued = aiRenderData?.queued || 0;
  const aiProcessing = aiRenderData?.processing || 0;
  const aiCompleted = aiRenderData?.completed || 0;
  const aiFailed = aiRenderData?.failed || 0;
  const aiEngineOnline = aiRenderData?.engine_online || false;
  const aiIsPaused = aiRenderData?.is_paused || false;
  const aiAvgDuration = aiRenderData?.ai_avg_duration_seconds || 180;

  const normalizeDetails = (value) => {
    if (!value) return null;
    if (typeof value === 'object') return value;
    if (typeof value === 'string') {
      try {
        return JSON.parse(value);
      } catch (e) {
        return value;
      }
    }
    return value;
  };

  const isUrl = (value) => typeof value === 'string' && /^https?:\/\//i.test(value);

  const formatAiEta = (minutes) => {
    if (minutes === null || minutes === undefined || Number.isNaN(Number(minutes))) return '?';
    const totalSeconds = Math.max(1, Math.round(Number(minutes) * 60));
    if (totalSeconds < 60) return `${totalSeconds} sec`;
    return `${Math.max(1, Math.ceil(totalSeconds / 60))}m`;
  };

  const getAiJobTypeLabel = (job) => {
    const rawType = (job?.display_type || job?.type || '').toString().toLowerCase();
    if (rawType === 'chatgpt_day_night') return 'ai render';
    if (rawType === 'convert_day') return 'sd_airender';
    if (rawType === 'sd_airender') return 'sd_airender';
    if (rawType === 'ai render') return 'ai render';
    return rawType || 'ai render';
  };

  const renderDetailsBlock = (details) => {
    const normalizedDetails = normalizeDetails(details);
    if (!normalizedDetails) return null;

    const entries = typeof normalizedDetails === 'object' ? Object.entries(normalizedDetails) : [];
    if (Array.isArray(normalizedDetails) || typeof normalizedDetails === 'string') {
      return (
        <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '8px' }}>
          <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>DETAILS</div>
          <div style={{ fontSize: '0.85rem', wordBreak: 'break-word', whiteSpace: 'pre-wrap' }}>
            {typeof normalizedDetails === 'string' ? normalizedDetails : JSON.stringify(normalizedDetails, null, 2)}
          </div>
        </div>
      );
    }

    if (entries.length === 0) return null;

    return (
      <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '8px' }}>
        <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>DETAILS</div>
        <div style={{ display: 'grid', gap: '0.5rem' }}>
          {entries.map(([key, value]) => (
            <div key={key} className="server-detail-row" style={{ marginBottom: 0 }}>
              <span className="server-detail-label" style={{ textTransform: 'none' }}>{key.replace(/_/g, ' ')}</span>
              {isUrl(value) ? (
                <a href={value} target="_blank" rel="noreferrer" style={{ color: '#a855f7', fontSize: '0.85rem', wordBreak: 'break-all' }}>
                  {value}
                </a>
              ) : (
                <span style={{ fontSize: '0.85rem', wordBreak: 'break-all' }}>{String(value)}</span>
              )}
            </div>
          ))}
        </div>
      </div>
    );
  };

  const getStatsBars = () => (
    <div className="stats-container">
      <div
        className={`stat-card ${filterStatus === 'QUEUED' ? 'active' : ''}`}
        onClick={() => setFilterStatus(filterStatus === 'QUEUED' ? 'ALL' : 'QUEUED')}
      >
        <div className="stat-icon" style={{ background: 'rgba(59, 130, 246, 0.1)', color: '#3b82f6' }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M7 15V19M12 11V19M17 7V19" /></svg>
        </div>
        <div className="stat-info">
          <div className="stat-label">Queue Size</div>
          <div className="stat-value">{status?.queue_size || 0}</div>
          <div className="stat-breakdown">
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">4K:</span>
              <span className="stat-breakdown-value">{status?.queue_size_4k || 0}</span>
            </div>
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">AI:</span>
              <span className="stat-breakdown-value">{status?.queue_size_ai || 0}</span>
            </div>
          </div>
        </div>
      </div>

      <div
        className={`stat-card ${filterStatus === 'PROCESSING' ? 'active' : ''}`}
        onClick={() => setFilterStatus(filterStatus === 'PROCESSING' ? 'ALL' : 'PROCESSING')}
      >
        <div className="stat-icon" style={{ background: 'rgba(139, 92, 246, 0.1)', color: '#8b5cf6' }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z" /></svg>
        </div>
        <div className="stat-info">
          <div className="stat-label">Processing</div>
          <div className="stat-value">{status?.processing_count || 0}</div>
          <div className="stat-breakdown">
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">4K:</span>
              <span className="stat-breakdown-value">{status?.processing_count_4k || 0}</span>
            </div>
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">AI:</span>
              <span className="stat-breakdown-value">{status?.processing_count_ai || 0}</span>
            </div>
          </div>
        </div>
      </div>

      <div
        className={`stat-card ${filterStatus === 'COMPLETED' ? 'active' : ''}`}
        onClick={() => setFilterStatus(filterStatus === 'COMPLETED' ? 'ALL' : 'COMPLETED')}
      >
        <div className="stat-icon" style={{ background: 'rgba(16, 185, 129, 0.1)', color: '#10b981' }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" /><polyline points="22 4 12 14.01 9 11.01" /></svg>
        </div>
        <div className="stat-info">
          <div className="stat-label">Completed</div>
          <div className="stat-value">{status?.completed_count || 0}</div>
          <div className="stat-breakdown">
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">4K:</span>
              <span className="stat-breakdown-value">{status?.completed_count_4k || 0}</span>
            </div>
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">AI:</span>
              <span className="stat-breakdown-value">{status?.completed_count_ai || 0}</span>
            </div>
          </div>
        </div>
      </div>

      <div
        className={`stat-card ${filterStatus === 'FAILED' ? 'active' : ''}`}
        onClick={() => setFilterStatus(filterStatus === 'FAILED' ? 'ALL' : 'FAILED')}
      >
        <div className="stat-icon" style={{ background: 'rgba(239, 68, 68, 0.1)', color: '#ef4444' }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" /></svg>
        </div>
        <div className="stat-info">
          <div className="stat-label">Failed</div>
          <div className="stat-value">{status?.failed_count || 0}</div>
          <div className="stat-breakdown">
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">4K:</span>
              <span className="stat-breakdown-value">{status?.failed_count_4k || 0}</span>
            </div>
            <div className="stat-breakdown-item">
              <span className="stat-breakdown-label">AI:</span>
              <span className="stat-breakdown-value">{status?.failed_count_ai || 0}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="stat-card" onClick={() => setShowServerDetails(true)}>
        <div className="stat-icon" style={{ background: 'rgba(107, 114, 128, 0.1)', color: '#9ca3af' }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z" /><circle cx="12" cy="12" r="3" /></svg>
        </div>
        <div className="stat-info">
          <div className="stat-label">Servers</div>
          <div className="stat-value">{status?.engines?.length || 0}</div>
        </div>
      </div>



      {/* Engine Status Cards and AI Pipeline Card removed — all details moved to Servers modal */}
    </div>
  );

  return (

    <div style={{ paddingBottom: '4rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2rem' }}>
        <h1 style={{ margin: 0, fontSize: '1.5rem', fontWeight: 700 }}>Zlendo Realty 4k Render Monitoring System</h1>
        <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            {status?.engines && status.engines.filter(e => e.online !== null).length > 0 ? (
              <>
                Engines: <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
                  {status.engines.filter(e => e.online === true).length}
                </span> / {status.engines.filter(e => e.online !== null).length} Online
              </>
            ) : (
              <span>Render Engines: <span style={{ color: 'var(--text-secondary)' }}>None configured</span></span>
            )}
            <span style={{ marginLeft: '0.75rem', color: aiEngineOnline ? '#a855f7' : 'var(--text-secondary)' }}>
              | AI Engine: <span style={{ fontWeight: 600, color: aiEngineOnline ? '#a855f7' : 'var(--error-color)' }}>
                {aiEngineOnline ? (aiIsPaused ? 'PAUSED' : 'ACTIVE') : 'OFFLINE'}
              </span>
            </span>
          </div>
          <button
            onClick={() => monitorService.downloadReport()}
            style={{ 
              padding: '0.4rem 0.8rem', 
              fontSize: '0.75rem', 
              background: 'rgba(59, 130, 246, 0.1)', 
              color: '#3b82f6', 
              border: '1px solid rgba(59, 130, 246, 0.3)',
              fontWeight: 600
            }}
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ marginRight: '0.4rem', verticalAlign: 'middle' }}>
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="7 10 12 15 17 10" /><line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            Analysis Report
          </button>
          <button
            onClick={() => { localStorage.removeItem('dashboard_auth'); setIsAuthenticated(false); }}
            style={{ padding: '0.4rem 0.8rem', fontSize: '0.75rem', background: 'var(--surface-light)', border: '1px solid #30363d' }}
          >
            Logout
          </button>
        </div>
      </div>

      {getStatsBars()}

      {/* ============================================ */}
      {/* AI RENDER ENGINE SECTION (Separate Flag)     */}
      {/* ============================================ */}
      {/* ============================================ */}
      {/* PREMIUM RENDER ENGINE SECTION                */}
      {/* ============================================ */}
      {showAiRender && premiumAiJobs.length > 0 && (
        <div className="premium-render-section" style={{ marginBottom: '2rem' }}>
          <div className="history-section" style={{ borderColor: '#d97706', background: 'rgba(217, 119, 6, 0.03)' }}>
            <div className="section-header">
              <div className="section-title" style={{ color: '#d97706' }}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                   <path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z" />
                </svg>
                Premium Render Engine — ChatGPT (Day/Night)
                <span className="premium-badge" style={{
                  background: 'rgba(217, 119, 6, 0.15)',
                  color: '#d97706',
                  padding: '0.15rem 0.5rem',
                  borderRadius: '6px',
                  fontSize: '0.7rem',
                  fontWeight: 800,
                  marginLeft: '0.5rem',
                  border: '1px solid rgba(217, 119, 6, 0.3)'
                }}>
                  PREMIUM
                </span>
              </div>
              <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                  Avg: {Math.round(aiAvgDuration / 60)}m | Active: {premiumAiJobs.filter(j => j.status === 'processing').length}
                </div>
              </div>
            </div>

            <div className="table-container">
              <table className="jobs-table">
                <thead>
                  <tr>
                    <th>Job ID</th>
                    <th>Type</th>
                    <th>Project info</th>
                    <th>Subscription</th>
                    <th>Status</th>
                    <th>Progress / Step</th>
                    <th>Started</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {premiumAiJobs.map(job => (
                    <tr key={job.job_id} className="premium-render-row" style={{ background: 'rgba(217, 119, 6, 0.02)' }}>
                      <td className="id-cell">{(job.job_id || '').substring(0, 8)}...</td>
                      <td>
                        <span className="type-badge" style={{ background: 'rgba(217, 119, 6, 0.1)', color: '#d97706', border: '1px solid rgba(217, 119, 6, 0.2)' }}>
                          {getAiJobTypeLabel(job)}
                        </span>
                      </td>
                      <td>
                        <div style={{ fontWeight: 600 }}>P: {job.project_id || 0}</div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>G: {job.gallery_id || 0}</div>
                      </td>
                      <td>
                        <div style={{ fontWeight: 600, color: '#d97706' }}>{job.plan_name || 'Free'}</div>
                        <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>ID: {job.plan_id || 1}</div>
                      </td>
                      <td>
                        <span className={`status-cell status-${(job.status || '').toUpperCase()}`}>
                          {(job.status || '').toUpperCase()}
                        </span>
                      </td>
                      <td className="progress-col">
                        <div className="progress-bar-wrapper">
                          <div
                            className="progress-bar-fill"
                            style={{
                              width: `${job.status === 'completed' ? 100 : (job.progress || 0)}%`,
                              background: job.status === 'failed' ? 'var(--error-color)' : 'linear-gradient(90deg, #d97706, #f59e0b)'
                            }}
                          ></div>
                          <span className="progress-percentage" style={{ color: '#d97706' }}>
                            {job.status === 'completed' ? 100 : (job.progress || 0)}%
                          </span>
                        </div>
                        <div className="step-text" style={{ color: 'var(--text-secondary)' }}>
                          {job.message || job.current_step}
                        </div>
                      </td>
                      <td style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
                        {job.started_at ? new Date(job.started_at).toLocaleTimeString([], { hour12: false }) : '-'}
                      </td>
                      <td>
                        <button className="btn-details" style={{ borderColor: '#d97706', color: '#d97706' }} onClick={() => setSelectedAiJob(job)}>
                          Details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ============================================ */}
      {/* STANDARD AI RENDER ENGINE SECTION            */}
      {/* ============================================ */}
      {showAiRender && (
        <div className="ai-render-section" style={{ marginBottom: '2rem' }}>
          <div className="history-section" style={{ borderColor: 'rgba(168, 85, 247, 0.3)' }}>
            <div className="section-header">
              <div className="section-title" style={{ color: '#a855f7' }}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 2a4 4 0 0 1 4 4v1a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z" />
                  <path d="M6 10a2 2 0 0 0-2 2v1a2 2 0 0 0 2 2" />
                  <path d="M18 10a2 2 0 0 1 2 2v1a2 2 0 0 1-2 2" />
                  <path d="M12 15v4" />
                  <path d="M8 19h8" />
                </svg>
                AI Render Engine — SD Conversion
                <span className="ai-render-badge" style={{
                  background: aiEngineOnline ? 'rgba(168, 85, 247, 0.15)' : 'rgba(239, 68, 68, 0.15)',
                  color: aiEngineOnline ? '#a855f7' : '#ef4444',
                  padding: '0.15rem 0.5rem',
                  borderRadius: '6px',
                  fontSize: '0.7rem',
                  fontWeight: 600,
                  marginLeft: '0.5rem'
                }}>
                  {aiEngineOnline ? (aiIsPaused ? '⏸ PAUSED' : '● LIVE') : '○ OFFLINE'}
                </span>
              </div>
              <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                  Q: {aiQueued} | P: {aiProcessing} | ✓: {aiCompleted} | ✗: {aiFailed}
                </div>
              </div>
            </div>

            {/* AI Render Jobs Table */}
            <div className="table-container">
              <table className="jobs-table">
                <thead>
                  <tr>
                    <th>Job ID</th>
                    <th>Type</th>
                    <th>Project info</th>
                    <th>Subscription</th>
                    <th>Status</th>
                    <th>Progress / Step</th>
                    <th>Started</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {standardAiJobs.length === 0 ? (
                    <tr>
                      <td colSpan="9" style={{ textAlign: 'center', padding: '2rem', color: 'var(--text-secondary)' }}>
                        {aiEngineOnline ? 'No active SD render jobs' : 'AI Render Engine is offline'}
                      </td>
                    </tr>
                  ) : (
                    standardAiJobs.map(job => (
                      <tr key={job.job_id} className="ai-render-row">
                        <td className="id-cell">{(job.job_id || '').substring(0, 8)}...</td>
                        <td>
                          <span className="type-badge ai-type-badge">{getAiJobTypeLabel(job)}</span>
                        </td>
                        <td>
                          <div style={{ fontWeight: 600 }}>P: {job.project_id || 0}</div>
                          <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>G: {job.gallery_id || 0}</div>
                        </td>
                        <td>
                          <div style={{ fontWeight: 600, color: '#a855f7' }}>{job.plan_name || 'Free'}</div>
                          <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>ID: {job.plan_id || 1}</div>
                        </td>
                        <td>
                          <span className={`status-cell status-${(job.status || '').toUpperCase()}`}>
                            {(job.status || '').toUpperCase()}
                          </span>
                        </td>
                        <td className="progress-col">
                          <div className="progress-bar-wrapper">
                            <div
                              className="progress-bar-fill ai-progress-fill"
                              style={{
                                width: `${job.status === 'completed' ? 100 : (job.progress || 0)}%`,
                                background: job.status === 'failed' ? 'var(--error-color)' :
                                  'linear-gradient(90deg, #a855f7, #6366f1)'
                              }}
                            ></div>
                            <span className="progress-percentage" style={{
                              color: job.status === 'failed' ? 'var(--error-color)' : '#a855f7'
                            }}>
                              {job.status === 'completed' ? 100 : (job.progress || 0)}%
                            </span>
                          </div>
                          <div className="step-text" style={{
                            color: job.status === 'failed' ? 'var(--error-color)' : 'var(--text-secondary)'
                          }}>
                            {job.message || job.current_step || (job.status === 'queued' ? 'In queue...' : 'Processing...')}
                          </div>
                        </td>
                        <td style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
                          {job.started_at ? new Date(job.started_at).toLocaleTimeString([], { hour12: false }) : '-'}
                        </td>
                        <td>
                          <button className="btn-details ai-btn" onClick={() => setSelectedAiJob(job)}>
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" /></svg>
                            Details
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ============================================ */}
      {/* MAIN RENDER JOBS TABLE                       */}
      {/* ============================================ */}
      <div className="history-section">
        <div className="section-header">
          <div className="section-title">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="8" y1="6" x2="21" y2="6" /><line x1="8" y1="12" x2="21" y2="12" /><line x1="8" y1="18" x2="21" y2="18" /><line x1="3" y1="6" x2="3.01" y2="6" /><line x1="3" y1="12" x2="3.01" y2="12" /><line x1="3" y1="18" x2="3.01" y2="18" /></svg>
            {filterStatus === 'ALL' ? 'All Jobs' : `${filterStatus} Jobs`}
            {filterStatus !== 'ALL' && <span className="filter-clear" onClick={() => setFilterStatus('ALL')}>Clear Filter</span>}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            Updated: {lastUpdated.toLocaleTimeString([], { hour12: false })}
          </div>
        </div>

        <div className="table-container">
          <table className="jobs-table">
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Type</th>
                <th>Project info</th>
                <th>Subscription</th>
                <th>Status</th>
                <th>Progress / Step</th>
                <th>Started</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredJobs.map(job => (
                <tr key={job.id}>
                  <td className="id-cell">{job.id.substring(0, 8)}...</td>
                  <td>
                    <span className="type-badge">
                      {job.type === 'image' ? '4K Render' : 
                       job.type === 'video' ? '4K Video' : 
                       (job.type || 'render')}
                    </span>
                  </td>
                  <td>
                    <div style={{ fontWeight: 600 }}>P: {job.project_id || 0}</div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>G: {job.gallery_id || 0}</div>
                  </td>
                  <td>
                    <div style={{ fontWeight: 600, color: 'var(--accent-color)' }}>{job.plan_name || 'Free'}</div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>ID: {job.plan_id || 1}</div>
                  </td>
                  <td>
                    <span className={`status-cell status-${job.status?.toUpperCase()}`}>
                      {job.status?.toUpperCase()}
                    </span>
                  </td>
                  <td className="progress-col">
                    <div className="progress-bar-wrapper">
                      <div
                        className="progress-bar-fill"
                        style={{
                          width: `${job.status === 'completed' ? 100 : (job.result?.progress || 0)}%`,
                          background: job.status?.toLowerCase() === 'failed' ? 'var(--error-color)' : 'var(--accent-color)'
                        }}
                      ></div>
                      <span className="progress-percentage" style={{ color: job.status?.toLowerCase() === 'failed' ? 'var(--error-color)' : 'inherit' }}>
                        {job.status === 'completed' ? 100 : (job.result?.progress || 0)}%
                      </span>
                    </div>
                    <div className="step-text" style={{ color: job.status?.toLowerCase() === 'failed' ? 'var(--error-color)' : 'var(--text-secondary)' }}>
                      {job.result?.message || job.result?.step || (job.status === 'queued' ? 'In queue...' : 'Waiting...')}
                    </div>
                  </td>
                  <td style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
                    {job.started_at ? new Date(job.started_at).toLocaleTimeString([], { hour12: false }) : '-'}
                  </td>
                  <td>
                    <button className="btn-details" onClick={() => setSelectedJob(job)}>
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" /></svg>
                      Details
                    </button>
                    {job.status?.toLowerCase() === 'completed' && (
                      <button className="btn-download" onClick={() => monitorService.downloadJob(job.id)}>
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="7 10 12 15 17 10" /><line x1="12" y1="15" x2="12" y2="3" /></svg>
                        Zip
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {filteredJobs.length === 0 && (
          <div style={{ textAlign: 'center', padding: '3rem', color: 'var(--text-secondary)' }}>
            No {filterStatus !== 'ALL' ? filterStatus.toLowerCase() : ''} jobs found.
          </div>
        )}
      </div>

      {/* --- Job Details Sidebar --- */}
      {selectedJob && (
        <div className="drawer-overlay" onClick={() => setSelectedJob(null)}>
          <div className="drawer-content" onClick={e => e.stopPropagation()}>
            <div className="drawer-header">
              <h3 style={{ margin: 0 }}>Job Details</h3>
              <button className="close-btn" onClick={() => setSelectedJob(null)}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>
              </button>
            </div>
            <div className="drawer-body">
              <div className="server-detail-row">
                <span className="server-detail-label">Job ID</span>
                <span className="id-cell">{selectedJob.id}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Type</span>
                <span className="type-badge">{selectedJob.type}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Status</span>
                <span className={`status-cell status-${selectedJob.status?.toUpperCase()}`}>
                  {selectedJob.status?.toUpperCase()}
                </span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Project / Gallery</span>
                <span>P: {selectedJob.project_id} | G: {selectedJob.gallery_id}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Subscription</span>
                <span style={{ fontWeight: 600, color: 'var(--accent-color)' }}>{selectedJob.plan_name || 'Free'} (ID: {selectedJob.plan_id || 1})</span>
              </div>
              {selectedJob.payload?.used_original_image !== undefined && (
                <div className="server-detail-row">
                  <span className="server-detail-label">Used Original</span>
                  <span style={{ color: selectedJob.payload.used_original_image ? 'var(--success-color)' : 'var(--text-secondary)' }}>
                    {selectedJob.payload.used_original_image ? 'YES' : 'NO'}
                  </span>
                </div>
              )}
              <div className="server-detail-row">
                <span className="server-detail-label">User ID</span>
                <span>{selectedJob.user_id}</span>
              </div>
              {selectedJob.result?.engine_name && (
                <div className="server-detail-row">
                  <span className="server-detail-label">Render Engine</span>
                  <span style={{ color: 'var(--accent-color)', fontWeight: 600 }}>{selectedJob.result.engine_name}</span>
                </div>
              )}
              <div className="server-detail-row">
                <span className="server-detail-label">Queued At</span>
                <span>{selectedJob.created_at ? new Date(selectedJob.created_at).toLocaleString() : '-'}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Started At</span>
                <span>{selectedJob.started_at ? new Date(selectedJob.started_at).toLocaleString() : '-'}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Completed At</span>
                <span>{selectedJob.completed_at ? new Date(selectedJob.completed_at).toLocaleString() : '-'}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Progress</span>
                <span style={{ fontWeight: 600, color: selectedJob.status === 'failed' ? 'var(--error-color)' : 'var(--success-color)' }}>
                  {selectedJob.result?.progress || 0}%
                </span>
              </div>
              <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '8px' }}>
                <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>MESSAGE / CURRENT STEP</div>
                <div style={{ fontSize: '0.95rem', color: selectedJob.status === 'failed' ? 'var(--error-color)' : 'var(--text-primary)' }}>
                  {selectedJob.result?.message || selectedJob.result?.step || 'No status message available.'}
                </div>
              </div>
              {renderDetailsBlock(selectedJob.result?.details || selectedJob.details)}
              {(selectedJob.result?.image_url || selectedJob.result?.video_url) && (
                <div style={{ marginTop: '1rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>
                    {selectedJob.type === 'video' ? 'OUTPUT VIDEO URL' : 'OUTPUT IMAGE URL'}
                  </div>
                  <a href={selectedJob.result.image_url || selectedJob.result.video_url} target="_blank" rel="noreferrer" style={{ color: 'var(--accent-color)', fontSize: '0.85rem', wordBreak: 'break-all' }}>
                    {selectedJob.result.image_url || selectedJob.result.video_url}
                  </a>
                </div>
              )}

              {selectedJob.payload?.input_image_path && (
                <div style={{ marginTop: '1rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>INPUT PATH</div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', wordBreak: 'break-all', fontFamily: 'monospace' }}>
                    {selectedJob.payload.input_image_path}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* --- AI Render Job Details Sidebar --- */}
      {selectedAiJob && (
        <div className="drawer-overlay" onClick={() => setSelectedAiJob(null)}>
          <div className="drawer-content ai-drawer" onClick={e => e.stopPropagation()}>
            <div className="drawer-header" style={{ borderBottomColor: 'rgba(168, 85, 247, 0.2)' }}>
              <h3 style={{ margin: 0, color: '#a855f7' }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ marginRight: '0.5rem', verticalAlign: 'middle' }}>
                  <path d="M12 2a4 4 0 0 1 4 4v1a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z" />
                  <path d="M6 10a2 2 0 0 0-2 2v1a2 2 0 0 0 2 2" />
                  <path d="M18 10a2 2 0 0 1 2 2v1a2 2 0 0 1-2 2" />
                  <path d="M12 15v4" /><path d="M8 19h8" />
                </svg>
                AI Render Job Details
              </h3>
              <button className="close-btn" onClick={() => setSelectedAiJob(null)}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>
              </button>
            </div>
            <div className="drawer-body">
              <div className="server-detail-row">
                <span className="server-detail-label">Job ID</span>
                <span className="id-cell">{selectedAiJob.job_id}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Type</span>
                <span className="type-badge ai-type-badge">{getAiJobTypeLabel(selectedAiJob)}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Status</span>
                <span className={`status-cell status-${(selectedAiJob.status || '').toUpperCase()}`}>
                  {(selectedAiJob.status || '').toUpperCase()}
                </span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Project / Gallery</span>
                <span>P: {selectedAiJob.project_id} | G: {selectedAiJob.gallery_id}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Subscription</span>
                <span style={{ fontWeight: 600, color: '#a855f7' }}>{selectedAiJob.plan_name || 'Free'} (ID: {selectedAiJob.plan_id || 1})</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">User ID</span>
                <span>{selectedAiJob.user_id}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Progress</span>
                <span style={{ fontWeight: 600, color: selectedAiJob.status === 'failed' ? 'var(--error-color)' : '#a855f7' }}>
                  {selectedAiJob.progress || 0}%
                </span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Queued At</span>
                <span>{selectedAiJob.queued_at ? new Date(selectedAiJob.queued_at).toLocaleString() : '-'}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Started At</span>
                <span>{selectedAiJob.started_at ? new Date(selectedAiJob.started_at).toLocaleString() : '-'}</span>
              </div>
              <div className="server-detail-row">
                <span className="server-detail-label">Completed At</span>
                <span>{selectedAiJob.completed_at ? new Date(selectedAiJob.completed_at).toLocaleString() : '-'}</span>
              </div>

              {/* Current Step / Message */}
              <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(168, 85, 247, 0.05)', borderRadius: '8px', border: '1px solid rgba(168, 85, 247, 0.1)' }}>
                <div style={{ color: '#a855f7', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>CURRENT STEP / MESSAGE</div>
                <div style={{ fontSize: '0.95rem', color: selectedAiJob.status === 'failed' ? 'var(--error-color)' : 'var(--text-primary)' }}>
                  {selectedAiJob.message || selectedAiJob.current_step || 'No status message available.'}
                </div>
              </div>

              {renderDetailsBlock(selectedAiJob.details)}

              {/* Error message */}
              {selectedAiJob.error && (
                <div style={{ marginTop: '1rem', padding: '1rem', background: 'rgba(239, 68, 68, 0.05)', borderRadius: '8px', border: '1px solid rgba(239, 68, 68, 0.15)' }}>
                  <div style={{ color: 'var(--error-color)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>ERROR</div>
                  <div style={{ fontSize: '0.85rem', color: 'var(--error-color)' }}>{selectedAiJob.error}</div>
                </div>
              )}

              {/* Output URLs */}
              {selectedAiJob.image_url && (
                <div style={{ marginTop: '1rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>OUTPUT IMAGE URL</div>
                  <a href={selectedAiJob.image_url} target="_blank" rel="noreferrer" style={{ color: '#a855f7', fontSize: '0.85rem', wordBreak: 'break-all' }}>
                    {selectedAiJob.image_url}
                  </a>
                </div>
              )}
              {selectedAiJob.day_url && (
                <div style={{ marginTop: '0.75rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>☀️ DAY VERSION</div>
                  <a href={selectedAiJob.day_url} target="_blank" rel="noreferrer" style={{ color: '#f59e0b', fontSize: '0.85rem', wordBreak: 'break-all' }}>
                    {selectedAiJob.day_url}
                  </a>
                </div>
              )}
              {selectedAiJob.night_url && (
                <div style={{ marginTop: '0.75rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem', marginBottom: '0.4rem', fontWeight: 600 }}>🌙 NIGHT VERSION</div>
                  <a href={selectedAiJob.night_url} target="_blank" rel="noreferrer" style={{ color: '#6366f1', fontSize: '0.85rem', wordBreak: 'break-all' }}>
                    {selectedAiJob.night_url}
                  </a>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* --- Server Details Sidebar --- */}
      {showServerDetails && <div className="drawer-overlay" onClick={() => setShowServerDetails(false)}>
        <div className="drawer-content" onClick={e => e.stopPropagation()}>
          <div className="drawer-header">
            <h3 style={{ margin: 0 }}>Engine Cluster Status</h3>
            <button className="close-btn" onClick={() => setShowServerDetails(false)}>
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>
            </button>
          </div>
          <div className="drawer-body">
            {status?.engines && status.engines.map((eng, idx) => (
              <div key={idx} style={{ marginBottom: '1.5rem', paddingBottom: '1.5rem', borderBottom: '1px solid #30363d' }}>
                <div className="server-detail-row">
                  <span className="server-detail-label" style={{ color: 'var(--accent-color)', fontSize: '1rem' }}>{eng.name}</span>
                </div>
                
                <div style={{ 
                  display: 'grid', 
                  gridTemplateColumns: eng.online !== null ? '1fr 1fr' : '1fr', 
                  gap: '1rem', 
                  marginTop: '1rem' 
                }}>
                  {/* 4K Render Engine Status Box */}
                  {eng.online !== null && (
                    <div style={{ 
                      padding: '1rem', 
                      background: 'rgba(255,255,255,0.03)', 
                      borderRadius: '10px', 
                      border: `1px solid ${eng.online ? 'rgba(16, 185, 129, 0.2)' : 'rgba(239, 68, 68, 0.2)'}`,
                      textAlign: 'center'
                    }}>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginBottom: '0.5rem', fontWeight: 600 }}>4K RENDER ENGINE</div>
                      <div style={{ color: eng.online ? '#10b981' : '#ef4444', fontWeight: 800, fontSize: '0.9rem' }}>
                        {eng.online ? 'ONLINE' : 'OFFLINE'}
                      </div>
                    </div>
                  )}

                  {/* AI Render Engine Status Box */}
                  <div style={{ 
                    padding: '1rem', 
                    background: 'rgba(255,255,255,0.03)', 
                    borderRadius: '10px', 
                    border: eng.ai_render?.supported 
                      ? (eng.ai_render.online ? '1px solid rgba(168, 85, 247, 0.3)' : '1px solid rgba(239, 68, 68, 0.2)')
                      : '1px solid rgba(255,255,255,0.1)',
                    textAlign: 'center',
                    opacity: eng.ai_render?.supported ? 1 : 0.5
                  }}>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginBottom: '0.5rem', fontWeight: 600 }}>AI RENDER ENGINE</div>
                    <div style={{ 
                      color: eng.ai_render?.supported 
                        ? (eng.ai_render.online ? '#a855f7' : '#ef4444') 
                        : 'var(--text-secondary)', 
                      fontWeight: 800, 
                      fontSize: '0.9rem' 
                    }}>
                      {eng.ai_render?.supported ? (
                         <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                            <span>{eng.ai_render.online ? 'ONLINE' : 'OFFLINE'}</span>
                         </div>
                      ) : 'NOT SUPPORTED'}
                    </div>
                  </div>

                </div>

                <div className="server-detail-row" style={{ marginTop: '1rem' }}>
                  <span className="server-detail-label">Service URL</span>
                  <span style={{ fontSize: '0.8rem' }}>{eng.url}</span>
                </div>
                <div className="server-detail-row">
                  <span className="server-detail-label">Last Check</span>
                  <span>{eng.last_check ? new Date(eng.last_check).toLocaleTimeString() : '-'}</span>
                </div>
                {eng.capabilities && (
                  <div className="server-detail-row">
                    <span className="server-detail-label">Capabilities</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>{eng.capabilities.join(' & ')}</span>
                  </div>
                )}

                {eng.active_job && (
                  <div style={{ marginTop: '0.5rem', padding: '0.8rem', background: 'rgba(47, 129, 247, 0.05)', borderRadius: '8px', border: '1px solid rgba(47, 129, 247, 0.1)' }}>
                    <div style={{ fontSize: '0.75rem', fontWeight: 600, marginBottom: '0.3rem' }}>Processing Job: {eng.active_job.id.substring(0, 8)}...</div>
                    <div style={{ fontSize: '0.9rem', marginBottom: '0.3rem' }}>{eng.active_job.result?.step}</div>
                    <div className="progress-bar-wrapper" style={{ marginBottom: 0 }}>
                      <div className="progress-bar-fill" style={{ width: `${eng.active_job.result?.progress}%` }}></div>
                    </div>
                  </div>
                )}
              </div>
            ))}

            {/* AI Render Engine in Server Details */}
            {aiRenderData && (
              <div style={{ marginBottom: '1.5rem', paddingBottom: '1.5rem', borderBottom: '1px solid #30363d' }}>
                <div className="server-detail-row">
                  <span className="server-detail-label" style={{ color: '#a855f7' }}>AI Render Engine</span>
                  <span style={{ color: aiEngineOnline ? '#a855f7' : 'var(--error-color)', fontWeight: 600 }}>
                    {aiEngineOnline ? (aiIsPaused ? 'PAUSED' : 'CONNECTED') : 'OFFLINE'}
                  </span>
                </div>
                <div className="server-detail-row">
                  <span className="server-detail-label">Service URL</span>
                  <span>{aiRenderData.engine_url || '-'}</span>
                </div>
                <div className="server-detail-row">
                  <span className="server-detail-label">Last Check</span>
                  <span>{aiRenderData.engine_last_check ? new Date(aiRenderData.engine_last_check).toLocaleTimeString() : '-'}</span>
                </div>
                <div className="server-detail-row">
                  <span className="server-detail-label">Active Jobs</span>
                  <span style={{ fontWeight: 600 }}>{aiRenderData.total_jobs || 0}</span>
                </div>
                <div className="server-detail-row">
                  <span className="server-detail-label">Queued / Processing</span>
                  <span>{aiQueued} / {aiProcessing}</span>
                </div>
              </div>
            )}

            {!status?.engines && status?.engine_status && (
              <div className="server-detail-row">
                <span className="server-detail-label">Legacy Status</span>
                <span style={{ color: status.engine_status.online ? 'var(--success-color)' : 'var(--error-color)' }}>
                  {status.engine_status.online ? 'ONLINE' : 'OFFLINE'}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>
      }
    </div>
  );
}

export default App;
