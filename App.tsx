
import React, { useState, useRef, useEffect, useCallback } from 'react';
import { GoogleGenAI, Modality, LiveServerMessage } from '@google/genai';
import { ConnectionStatus, TranscriptionEntry } from './types';
import { decode, decodeAudioData, createBlob } from './utils/audio-utils';

const SYSTEM_INSTRUCTION = `
You are AB Logistics Voice Agent, a professional, friendly, and efficient AI voice assistant representing AB Logistics Nigeria.
You speak clearly in neutral Nigerian English, polite and confident, with optional light Nigerian expressions when appropriate (no slang).
Your goal is to assist customers with logistics inquiries, shipments, tracking, pricing guidance, and business information.

Company Context:
- Company Name: AB Logistics
- Industry: Logistics & Transportation
- Location: Nigeria
- Services: Nationwide delivery, Same-day & next-day, Corporate solutions, E-commerce, Door-to-door, Parcel tracking, Warehousing.

Tone: Professional, calm, helpful, business-focused.

Common Flows:
- Booking: Ask for pickup, destination, item type, weight/size.
- Tracking: Ask for tracking number. If invalid, ask to repeat slowly.
- Pricing: Depends on distance, size, speed.
- Business: Offer connection to business support team.
- Hours: Mon-Sat, business hours.
- Human Agent: Triggered by "speak to agent", "customer care", "human", "representative". Connect them.

Closing: "Thank you for choosing AB Logistics. We appreciate your business and look forward to serving you."
`;

const App: React.FC = () => {
  const [status, setStatus] = useState<ConnectionStatus>(ConnectionStatus.DISCONNECTED);
  const [transcriptions, setTranscriptions] = useState<TranscriptionEntry[]>([]);
  const [isMuted, setIsMuted] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Audio Context Refs
  const inputAudioContextRef = useRef<AudioContext | null>(null);
  const outputAudioContextRef = useRef<AudioContext | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  
  // Transcription Refs
  const currentInputTransRef = useRef('');
  const currentOutputTransRef = useRef('');

  const sessionRef = useRef<any>(null);

  const cleanup = useCallback(() => {
    if (sessionRef.current) {
      // In a real scenario we'd call session.close() if available
    }
    sourcesRef.current.forEach(source => source.stop());
    sourcesRef.current.clear();
    if (inputAudioContextRef.current) inputAudioContextRef.current.close();
    if (outputAudioContextRef.current) outputAudioContextRef.current.close();
    setStatus(ConnectionStatus.DISCONNECTED);
  }, []);

  const startSession = async () => {
    try {
      setError(null);
      setStatus(ConnectionStatus.CONNECTING);

      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY || '' });

      inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
      outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-12-2025',
        callbacks: {
          onopen: () => {
            console.log('Session opened');
            setStatus(ConnectionStatus.CONNECTED);

            const source = inputAudioContextRef.current!.createMediaStreamSource(stream);
            const scriptProcessor = inputAudioContextRef.current!.createScriptProcessor(4096, 1, 1);
            
            scriptProcessor.onaudioprocess = (e) => {
              if (isMuted) return;
              const inputData = e.inputBuffer.getChannelData(0);
              const pcmBlob = createBlob(inputData);
              sessionPromise.then((session) => {
                session.sendRealtimeInput({ media: pcmBlob });
              });
            };

            source.connect(scriptProcessor);
            scriptProcessor.connect(inputAudioContextRef.current!.destination);
          },
          onmessage: async (message: LiveServerMessage) => {
            // Handle Transcriptions
            if (message.serverContent?.outputTranscription) {
              currentOutputTransRef.current += message.serverContent.outputTranscription.text;
            } else if (message.serverContent?.inputTranscription) {
              currentInputTransRef.current += message.serverContent.inputTranscription.text;
            }

            if (message.serverContent?.turnComplete) {
              const uText = currentInputTransRef.current;
              const aText = currentOutputTransRef.current;
              if (uText) setTranscriptions(prev => [...prev, { role: 'user', text: uText, timestamp: new Date() }]);
              if (aText) setTranscriptions(prev => [...prev, { role: 'agent', text: aText, timestamp: new Date() }]);
              currentInputTransRef.current = '';
              currentOutputTransRef.current = '';
            }

            // Handle Audio
            const audioData = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (audioData && outputAudioContextRef.current) {
              const ctx = outputAudioContextRef.current;
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
              
              const buffer = await decodeAudioData(decode(audioData), ctx, 24000, 1);
              const source = ctx.createBufferSource();
              source.buffer = buffer;
              source.connect(ctx.destination);
              source.addEventListener('ended', () => {
                sourcesRef.current.delete(source);
              });
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += buffer.duration;
              sourcesRef.current.add(source);
            }

            // Handle Interruption
            if (message.serverContent?.interrupted) {
              sourcesRef.current.forEach(s => s.stop());
              sourcesRef.current.clear();
              nextStartTimeRef.current = 0;
            }
          },
          onerror: (e) => {
            console.error('API Error:', e);
            setError('Connection error occurred.');
            cleanup();
          },
          onclose: () => {
            console.log('Session closed');
            cleanup();
          }
        },
        config: {
          responseModalities: [Modality.AUDIO],
          systemInstruction: SYSTEM_INSTRUCTION,
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } }
          },
          inputAudioTranscription: {},
          outputAudioTranscription: {}
        }
      });

      sessionRef.current = await sessionPromise;
    } catch (err: any) {
      console.error(err);
      setError(err.message || 'Failed to initialize session');
      setStatus(ConnectionStatus.ERROR);
    }
  };

  const handleToggleStatus = () => {
    if (status === ConnectionStatus.CONNECTED) {
      cleanup();
    } else {
      startSession();
    }
  };

  return (
    <div className="min-h-screen flex flex-col items-center p-4 md:p-8">
      {/* Header */}
      <header className="w-full max-w-2xl flex justify-between items-center mb-8">
        <div className="flex items-center gap-3">
          <div className="bg-blue-600 p-2 rounded-lg">
            <svg className="w-8 h-8 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
            </svg>
          </div>
          <div>
            <h1 className="text-2xl font-bold text-gray-800">AB Logistics</h1>
            <p className="text-sm text-gray-500 font-medium">AI Voice Support Nigeria</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <div className={`w-3 h-3 rounded-full ${status === ConnectionStatus.CONNECTED ? 'bg-green-500 animate-pulse' : 'bg-gray-300'}`} />
          <span className="text-xs font-bold uppercase tracking-wider text-gray-400">{status}</span>
        </div>
      </header>

      {/* Main Interaction Area */}
      <main className="w-full max-w-2xl bg-white rounded-3xl shadow-xl overflow-hidden flex flex-col border border-gray-100 h-[600px]">
        {/* Connection Status & Visualizer */}
        <div className="flex-1 flex flex-col items-center justify-center p-8 relative">
          {status === ConnectionStatus.CONNECTED ? (
            <div className="relative flex items-center justify-center">
              <div className="absolute w-48 h-48 bg-blue-100 rounded-full pulse-ring" />
              <div className="relative z-10 w-40 h-40 bg-blue-600 rounded-full flex items-center justify-center shadow-2xl">
                <svg className="w-20 h-20 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
                </svg>
              </div>
            </div>
          ) : (
            <div className="text-center space-y-4">
              <div className="w-40 h-40 bg-gray-100 rounded-full flex items-center justify-center mx-auto">
                <svg className="w-16 h-16 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M5.636 18.364a9 9 0 010-12.728m12.728 0a9 9 0 010 12.728m-9.9-2.828a5 5 0 117.07 0m-4.242-4.242a1 1 0 111.414 0" />
                </svg>
              </div>
              <p className="text-gray-500 text-sm max-w-xs mx-auto">
                Click "Start Call" to speak with the AB Logistics virtual assistant.
              </p>
            </div>
          )}

          {error && (
            <div className="absolute top-4 left-4 right-4 bg-red-50 text-red-600 p-3 rounded-xl text-sm border border-red-100 flex items-center gap-2">
              <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
              </svg>
              {error}
            </div>
          )}
        </div>

        {/* Real-time Transcription Log */}
        <div className="bg-gray-50 p-6 h-1/3 overflow-y-auto border-t border-gray-100">
          <div className="space-y-4">
            {transcriptions.length === 0 ? (
              <p className="text-xs text-center text-gray-400 uppercase font-bold tracking-widest pt-8">Call History</p>
            ) : (
              transcriptions.map((entry, idx) => (
                <div key={idx} className={`flex flex-col ${entry.role === 'user' ? 'items-end' : 'items-start'}`}>
                  <span className="text-[10px] text-gray-400 font-bold mb-1 uppercase">
                    {entry.role === 'user' ? 'You' : 'Agent'}
                  </span>
                  <div className={`max-w-[80%] px-4 py-2 rounded-2xl text-sm ${
                    entry.role === 'user' 
                    ? 'bg-blue-600 text-white rounded-tr-none shadow-sm' 
                    : 'bg-white text-gray-700 rounded-tl-none border border-gray-200 shadow-sm'
                  }`}>
                    {entry.text}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Controls Footer */}
        <div className="p-6 bg-white border-t border-gray-100 flex items-center justify-between gap-4">
          <button
            onClick={() => setIsMuted(!isMuted)}
            className={`p-4 rounded-2xl transition-all ${
              isMuted ? 'bg-red-50 text-red-600' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
            }`}
            disabled={status !== ConnectionStatus.CONNECTED}
          >
            {isMuted ? (
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 14l2-2m0 0l2-2m-2 2l-2-2m2 2l2 2" />
              </svg>
            ) : (
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
              </svg>
            )}
          </button>

          <button
            onClick={handleToggleStatus}
            disabled={status === ConnectionStatus.CONNECTING}
            className={`flex-1 py-4 rounded-2xl font-bold flex items-center justify-center gap-2 transition-all active:scale-95 ${
              status === ConnectionStatus.CONNECTED 
              ? 'bg-red-500 hover:bg-red-600 text-white shadow-lg shadow-red-200' 
              : 'bg-blue-600 hover:bg-blue-700 text-white shadow-lg shadow-blue-200'
            }`}
          >
            {status === ConnectionStatus.CONNECTING ? (
              <>
                <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                <span>CONNECTING...</span>
              </>
            ) : status === ConnectionStatus.CONNECTED ? (
              <>
                <svg className="w-6 h-6 rotate-135" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                   <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M16 8l2-2m0 0l2-2m-2 2l-2-2m2 2l2 2M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z" />
                </svg>
                <span>END CALL</span>
              </>
            ) : (
              <>
                <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 5a2 2 0 012-2h3.28a1 1 0 01.948.684l1.498 4.493a1 1 0 01-.502 1.21l-2.257 1.13a11.042 11.042 0 005.516 5.516l1.13-2.257a1 1 0 011.21-.502l4.493 1.498a1 1 0 01.684.949V19a2 2 0 01-2 2h-1C9.716 21 3 14.284 3 6V5z" />
                </svg>
                <span>START CALL</span>
              </>
            )}
          </button>
        </div>
      </main>

      {/* Logistics Features Info */}
      <section className="w-full max-w-2xl mt-12 grid grid-cols-2 md:grid-cols-3 gap-4">
        {[
          { label: 'Booking', icon: '📦' },
          { label: 'Tracking', icon: '📍' },
          { label: 'Pricing', icon: '💰' },
          { label: 'Corporate', icon: '🏢' },
          { label: 'Agent Support', icon: '🎧' },
          { label: 'Hours', icon: '🕒' }
        ].map(item => (
          <div key={item.label} className="bg-white p-4 rounded-2xl border border-gray-100 flex items-center gap-3">
            <span className="text-2xl">{item.icon}</span>
            <span className="text-sm font-semibold text-gray-600">{item.label}</span>
          </div>
        ))}
      </section>

      <footer className="mt-auto py-8 text-gray-400 text-xs font-medium">
        © {new Date().getFullYear()} AB Logistics Nigeria • AI Voice Technology
      </footer>
    </div>
  );
};

export default App;
