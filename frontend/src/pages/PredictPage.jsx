import { useState, useEffect, useRef } from "react";

function PredictPage() {
  const [messages, setMessages] = useState([
    {
      sender: "bot",
      text: "👋 Hello! I'm your AI Drug Recommendation Assistant. Please describe your symptoms, and I'll help you find the right medications.",
      timestamp: new Date(),
    },
  ]);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState(null);
  const [conversationStage, setConversationStage] = useState("greeting");
  const [suggestions, setSuggestions] = useState([]);
  const messagesEndRef = useRef(null);

  // Quick symptoms for the sidebar
  const quickSymptoms = [
    {
      label: "Low mood",
      value: "Feeling sad, hopeless, lost interest in activities",
    },
    {
      label: "High thirst",
      value: "Extreme thirst, frequent urination, fatigue",
    },
    {
      label: "Headache and dizziness",
      value: "Headaches, dizziness, chest pain",
    },
    {
      label: "Anxiety symptoms",
      value: "Anxiety, racing thoughts, panic attacks",
    },
    {
      label: "Stomach discomfort",
      value: "Nausea, stomach pain, loss of appetite",
    },
  ];

  // Auto-scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Load or create session ID
  useEffect(() => {
    let storedSessionId = localStorage.getItem("chat_session_id");
    if (!storedSessionId) {
      storedSessionId = generateSessionId();
      localStorage.setItem("chat_session_id", storedSessionId);
    }
    setSessionId(storedSessionId);
  }, []);

  const generateSessionId = () => {
    return "session_" + Date.now() + "_" + Math.random().toString(36).substr(2, 9);
  };

  const sendMessage = async (messageText = null) => {
    const userText = messageText || input.trim();
    
    if (!userText) {
      return;
    }

    // Clear input if not from quick suggestion
    if (!messageText) {
      setInput("");
    }

    // Add user message to chat
    setMessages((prev) => [
      ...prev,
      {
        sender: "user",
        text: userText,
        timestamp: new Date(),
      },
    ]);

    setLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:5000/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: userText,
          session_id: sessionId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || "Something went wrong");
      }

      // Update session ID if new one was created
      if (data.session_id && data.session_id !== sessionId) {
        setSessionId(data.session_id);
        localStorage.setItem("chat_session_id", data.session_id);
      }

      // Update conversation stage
      setConversationStage(data.stage);

      // Set suggestions for next steps
      if (data.suggestions) {
        setSuggestions(data.suggestions);
      } else {
        setSuggestions(getContextSuggestions(data.stage, data));
      }

      // Add bot response
      const botMessage = {
        sender: "bot",
        text: data.reply,
        timestamp: new Date(),
      };

      // If there are recommendations, add them in a nice format
      if (data.recommendations && data.recommendations.length > 0) {
        setMessages((prev) => [...prev, botMessage]);
        
        // Add a formatted recommendations card
        const recommendationsCard = {
          sender: "bot",
          type: "recommendations",
          recommendations: data.recommendations,
          condition: data.predicted_condition,
          confidence: data.confidence,
          timestamp: new Date(),
        };
        
        setMessages((prev) => [...prev, recommendationsCard]);
      } else {
        setMessages((prev) => [...prev, botMessage]);
      }

      // Show collected info summary if available
      if (data.collected_info && Object.values(data.collected_info).some(v => v && v.length > 0)) {
        const infoSummary = {
          sender: "bot",
          type: "info",
          collectedInfo: data.collected_info,
          timestamp: new Date(),
        };
        setMessages((prev) => [...prev, infoSummary]);
      }

    } catch (error) {
      console.error("Chat error:", error);
      setMessages((prev) => [
        ...prev,
        {
          sender: "bot",
          text: "❌ Sorry, I'm having trouble connecting. Please make sure the backend server is running on http://127.0.0.1:5000",
          type: "error",
          timestamp: new Date(),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const getContextSuggestions = (stage, data) => {
    switch (stage) {
      case "collecting_symptoms":
        return [
          "I have a headache and feel dizzy",
          "I feel sad and can't sleep",
          "I'm very thirsty and tired",
          "I have chest pain"
        ];
      case "asking_duration":
        return ["2 days", "1 week", "3 months", "Since yesterday"];
      case "asking_severity":
        return ["Mild", "Moderate", "Severe", "8 out of 10"];
      case "recommending":
        return [
          "Show similar medications",
          "More details about these drugs",
          "Provide feedback",
          "Start over with new symptoms"
        ];
      default:
        return [
          "I have a headache",
          "I feel tired and sad",
          "Help me with my symptoms"
        ];
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const resetConversation = async () => {
    if (sessionId) {
      try {
        await fetch("http://127.0.0.1:5000/reset", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            session_id: sessionId,
          }),
        });
      } catch (error) {
        console.error("Reset error:", error);
      }
    }
    
    // Generate new session ID
    const newSessionId = generateSessionId();
    setSessionId(newSessionId);
    localStorage.setItem("chat_session_id", newSessionId);
    
    // Reset messages
    setMessages([
      {
        sender: "bot",
        text: "🔄 Conversation reset! Let's start over. Please describe your symptoms.",
        timestamp: new Date(),
      },
    ]);
    setConversationStage("greeting");
    setSuggestions([]);
    setInput("");
  };

  const formatTimestamp = (date) => {
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  // Component for rendering recommendations card
  const RecommendationsCard = ({ recommendations, condition, confidence }) => (
    <div className="recommendations-card">
      <div className="card-header">
        <span className="condition-badge">{condition || "Predicted Condition"}</span>
        <span className="confidence-badge">{(confidence * 100).toFixed(1)}% confidence</span>
      </div>
      <div className="card-body">
        <h4>💊 Recommended Medications</h4>
        {recommendations.map((drug, idx) => (
          <div key={idx} className="drug-item">
            <div className="drug-name">
              <strong>{idx + 1}. {drug.drugName}</strong>
            </div>
            <div className="drug-stats">
              <span>⭐ {drug.avgRating}/5.0</span>
              <span>📝 {drug.reviewCount} reviews</span>
              <span>👍 {drug.usefulCount} found helpful</span>
            </div>
          </div>
        ))}
      </div>
      <div className="card-footer">
        <small>⚠️ Always consult a healthcare professional before taking any medication</small>
      </div>
    </div>
  );

  // Component for collected info card
  const InfoCard = ({ collectedInfo }) => (
    <div className="info-card">
      <div className="info-header">📋 Symptoms Collected</div>
      <div className="info-body">
        {collectedInfo.symptoms && collectedInfo.symptoms.length > 0 && (
          <p><strong>Symptoms:</strong> {collectedInfo.symptoms.join(", ")}</p>
        )}
        {collectedInfo.duration && (
          <p><strong>Duration:</strong> {collectedInfo.duration}</p>
        )}
        {collectedInfo.severity && (
          <p><strong>Severity:</strong> {collectedInfo.severity}</p>
        )}
      </div>
    </div>
  );

  return (
    <section className="chat-page">
      <div className="workspace-grid">
        <div className="quick-actions">
          <div className="quick-action-card">
            <h3 className="panel-title">Quick Symptom Sets</h3>
            <p className="panel-subtitle">Use one of the below if you have any</p>

            <div className="example-grid">
              {quickSymptoms.map((symptom) => (
                <button
                  key={symptom.value}
                  className="example-button"
                  onClick={() => setInput(symptom.value)}
                >
                  <span className="example-tag">{symptom.label}</span>
                  <div>{symptom.value}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="quick-action-card">
           
            <button onClick={resetConversation} className="reset-conversation-btn">
              🔄 New Conversation
            </button>
          </div>
        </div>

        <div className="results-card">
          <div className="chat-messages">
            {messages.map((msg, index) => (
              <div key={index}>
                {msg.sender === "user" ? (
                  <div className="message user-message">
                    <div className="message-content">
                      <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit", margin: 0 }}>
                        {msg.text}
                      </pre>
                    </div>
                    <div className="message-time">{formatTimestamp(msg.timestamp)}</div>
                  </div>
                ) : msg.type === "recommendations" ? (
                  <div className="message bot-message">
                    <div className="message-bubble">
                      <RecommendationsCard 
                        recommendations={msg.recommendations}
                        condition={msg.condition}
                        confidence={msg.confidence}
                      />
                      <div className="message-time">{formatTimestamp(msg.timestamp)}</div>
                    </div>
                  </div>
                ) : msg.type === "info" ? (
                  <div className="message bot-message">
                    <div className="message-bubble">
                      <InfoCard collectedInfo={msg.collectedInfo} />
                      <div className="message-time">{formatTimestamp(msg.timestamp)}</div>
                    </div>
                  </div>
                ) : (
                  <div className="message bot-message">
                    <div className="message-bubble">
                      <div className="bot-avatar">🤖</div>
                      <div className="message-text">
                        <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit", margin: 0 }}>
                          {msg.text}
                        </pre>
                      </div>
                      <div className="message-time">{formatTimestamp(msg.timestamp)}</div>
                    </div>
                  </div>
                )}
              </div>
            ))}

            {loading && (
              <div className="message bot-message">
                <div className="message-bubble">
                  <div className="bot-avatar">🤖</div>
                  <div className="typing-indicator">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                </div>
              </div>
            )}
            
            <div ref={messagesEndRef} />
          </div>

          {suggestions.length > 0 && !loading && (
            <div className="suggestions-container">
              <div className="suggestions-label"> Suggested responses:</div>
              <div className="suggestions-buttons">
                {suggestions.slice(0, 4).map((suggestion, idx) => (
                  <button
                    key={idx}
                    className="suggestion-btn"
                    onClick={() => sendMessage(suggestion)}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="chat-input-area">
            <textarea
              placeholder="Type your message here... (e.g., I have a headache and feel dizzy)"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={loading}
              rows={2}
            />
            <button onClick={() => sendMessage()} disabled={loading || !input.trim()}>
              {loading ? "⏳" : "📤 Send"}
            </button>
          </div>
        </div>
      </div>

      <style jsx>{`
        .chat-page {
          max-width: 1400px;
          margin: 0 auto;
          padding: 2rem;
          font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
          background: #f5f7fb;
          min-height: 100vh;
        }

        /* Workspace Grid */
        .workspace-grid {
          display: grid;
          grid-template-columns: 320px 1fr;
          gap: 1.5rem;
        }

        .quick-actions {
          display: flex;
          flex-direction: column;
          gap: 1.5rem;
        }

        .quick-action-card {
          background: white;
          padding: 1.5rem;
          border-radius: 1rem;
          border: 1px solid #eef2f6;
        }

        .panel-title {
          font-size: 1.25rem;
          font-weight: 600;
          margin: 0 0 0.25rem 0;
          color: #0f172a;
        }

        .panel-subtitle {
          color: #64748b;
          font-size: 0.875rem;
          margin-bottom: 1.25rem;
        }

        .example-grid {
          display: flex;
          flex-direction: column;
          gap: 0.75rem;
        }

        .example-button {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 0.75rem;
          padding: 0.75rem;
          text-align: left;
          cursor: pointer;
          transition: all 0.2s;
          font-size: 0.875rem;
          color: #1e293b;
        }

        .example-button:hover {
          background: #eef2ff;
          border-color: #cbd5e1;
        }

        .example-tag {
          display: inline-block;
          background: #e2e8f0;
          padding: 0.2rem 0.5rem;
          border-radius: 0.5rem;
          font-size: 0.7rem;
          font-weight: 600;
          margin-bottom: 0.5rem;
          color: #475569;
        }

        .pill-row {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          margin-bottom: 1rem;
        }

        .chip {
          background: #f1f5f9;
          padding: 0.3rem 0.8rem;
          border-radius: 2rem;
          font-size: 0.8rem;
          color: #334155;
        }

        .reset-conversation-btn {
          background: #f1f5f9;
          border: 1px solid #e2e8f0;
          padding: 0.6rem 1.2rem;
          border-radius: 2rem;
          color: #475569;
          cursor: pointer;
          font-weight: 500;
          transition: all 0.2s;
          width: 100%;
          margin-top: 0.5rem;
        }

        .reset-conversation-btn:hover {
          background: #e2e8f0;
        }

        /* Chat Area */
        .results-card {
          background: white;
          border-radius: 1rem;
          border: 1px solid #eef2f6;
          display: flex;
          flex-direction: column;
          overflow: hidden;
          height: 70vh;
        }

        .chat-messages {
          flex: 1;
          overflow-y: auto;
          padding: 1rem;
          display: flex;
          flex-direction: column;
          gap: 1rem;
        }

        .message {
          display: flex;
          animation: fadeIn 0.3s ease;
        }

        .user-message {
          justify-content: flex-end;
        }

        .bot-message {
          justify-content: flex-start;
        }

        .message-bubble {
          max-width: 80%;
          padding: 0.75rem;
          border-radius: 12px;
          position: relative;
        }

        .user-message .message-content {
          background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
          color: white;
          padding: 0.75rem;
          border-radius: 12px;
          max-width: 80%;
        }

        .bot-message .message-bubble {
          background: #f3f4f6;
          color: #1f2937;
        }

        .bot-avatar {
          position: absolute;
          left: -30px;
          top: 0;
          font-size: 1.2rem;
        }

        .message-time {
          font-size: 0.7rem;
          color: #9ca3af;
          margin-top: 0.25rem;
        }

        .typing-indicator {
          display: flex;
          gap: 4px;
          padding: 8px;
        }

        .typing-indicator span {
          width: 8px;
          height: 8px;
          background: #9ca3af;
          border-radius: 50%;
          animation: bounce 0.5s infinite;
        }

        .typing-indicator span:nth-child(2) { animation-delay: 0.1s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.2s; }

        @keyframes bounce {
          0%, 100% { transform: translateY(0); }
          50% { transform: translateY(-5px); }
        }

        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(10px); }
          to { opacity: 1; transform: translateY(0); }
        }

        .recommendations-card, .info-card {
          background: white;
          border-radius: 8px;
          overflow: hidden;
          box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }

        .card-header {
          background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
          color: white;
          padding: 0.75rem;
          display: flex;
          justify-content: space-between;
        }

        .condition-badge {
          background: rgba(255,255,255,0.2);
          padding: 4px 8px;
          border-radius: 4px;
          font-size: 0.85rem;
        }

        .confidence-badge {
          background: rgba(255,255,255,0.2);
          padding: 4px 8px;
          border-radius: 4px;
          font-size: 0.85rem;
        }

        .card-body {
          padding: 1rem;
        }

        .drug-item {
          border-bottom: 1px solid #e5e7eb;
          padding: 0.75rem 0;
        }

        .drug-name {
          font-size: 1rem;
          margin-bottom: 0.5rem;
        }

        .drug-stats {
          display: flex;
          gap: 1rem;
          font-size: 0.85rem;
          color: #6b7280;
        }

        .card-footer {
          background: #fef3c7;
          padding: 0.75rem;
          font-size: 0.75rem;
          color: #92400e;
        }

        .info-card .info-header {
          background: #e0e7ff;
          padding: 0.75rem;
          font-weight: bold;
        }

        .info-card .info-body {
          padding: 0.75rem;
        }

        .suggestions-container {
          padding: 0.75rem 1rem;
          background: #f9fafb;
          border-top: 1px solid #e5e7eb;
          border-bottom: 1px solid #e5e7eb;
        }

        .suggestions-label {
          font-size: 0.75rem;
          color: #6b7280;
          margin-bottom: 0.5rem;
        }

        .suggestions-buttons {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
        }

        .suggestion-btn {
          background: #667eea;
          border: 1px solid #d1d5db;
          padding: 4px 10px;
          border-radius: 16px;
          font-size: 0.75rem;
          cursor: pointer;
          transition: all 0.2s;
        }

        .suggestion-btn:hover {
          background: #667eea;
          color: white;
          border-color: #667eea;
        }

        .chat-input-area {
          display: flex;
          gap: 0.75rem;
          padding: 1rem;
          background: white;
          border-top: 1px solid #eef2f6;
        }

        .chat-input-area textarea {
          flex: 1;
          padding: 0.75rem;
          border: 1px solid #e2e8f0;
          border-radius: 0.75rem;
          font-size: 0.9rem;
          font-family: inherit;
          resize: none;
        }

        .chat-input-area textarea:focus {
          outline: none;
          border-color: #667eea;
          box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.1);
        }

        .chat-input-area button {
          background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
          color: white;
          border: none;
          padding: 0 1.5rem;
          border-radius: 0.75rem;
          font-weight: 500;
          cursor: pointer;
          transition: opacity 0.2s;
        }

        .chat-input-area button:disabled {
          opacity: 0.6;
          cursor: not-allowed;
        }

        @media (max-width: 900px) {
          .workspace-grid {
            grid-template-columns: 1fr;
          }
          .chat-page {
            padding: 1rem;
          }
        }
      `}</style>
    </section>
  );
}

export default PredictPage;