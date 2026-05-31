# Caribbean Music Instructor Agent — Product Requirements Document (PRD)

> **Version:** 1.0.0  
> **Date:** 2026-05-31  
> **Author:** Juan Corsino  
> **Repository:** https://github.com/9ninth/caribbean-music-agent

---

## 1. Overview

### 1.1 Product Vision
An AI-powered interactive music tutor that teaches Caribbean music genres by isolating individual instruments from real music tracks using Meta's SAM Audio (Segment Anything Model for Audio), and delivering structured, genre-aware lessons through a conversational interface.

### 1.2 Problem Statement
Learning Caribbean music rhythms (clave patterns, conga tumbao, dembow riddim) is difficult because:
- Instructional resources are mostly video-based with no interactive feedback
- Students can't easily isolate and hear individual instruments in dense, multi-layered tracks
- No existing tool combines real audio separation with structured pedagogy for Caribbean genres
- Existing music theory tools focus on Western classical or pop, not Afro-Caribbean rhythmic traditions

### 1.3 Target Users
- Music students learning Caribbean instruments (conga, claves, steel pan, güira, tambora)
- Intermediate musicians wanting to understand rhythmic layering in salsa, merengue, bachata
- Music producers studying Caribbean genre structure
- Dance instructors who need to isolate rhythm sections for teaching

---

## 2. Requirements

### 2.1 Functional Requirements

| ID | Requirement | Priority | Status |
|---|---|---|---|
| FR-01 | Accept audio files (WAV, MP3, FLAC) as input tracks | P0 | ✅ Built |
| FR-02 | Isolate any instrument from a full track using text prompts via SAM Audio | P0 | ✅ Built |
| FR-03 | Support all 6 Caribbean genres: salsa, merengue, bachata, soca, calypso, reggaeton | P0 | ✅ Built |
| FR-04 | Provide structured multi-step lesson plans per genre and difficulty level | P0 | ✅ Built |
| FR-05 | Support time-span isolation (extract instrument from specific bars/seconds) | P1 | ✅ Built |
| FR-06 | Deliver lessons through conversational LLM tutor with genre context | P0 | ✅ Built |
| FR-07 | Route user intents (teach, isolate, quiz, explain, next step) to actions | P0 | ✅ Built |
| FR-08 | Serve separated audio files via HTTP for playback or download | P1 | ✅ Built |
| FR-09 | Provide instrument-to-SAM-prompt mapping per genre | P1 | ✅ Built |
| FR-10 | Support quiz questions at end of each lesson | P2 | ✅ Built |
| FR-11 | Expose REST API for third-party integrations (Discord bot, web app) | P1 | ✅ Built |
| FR-12 | Transcribe separated audio to MIDI notation (note detection) | P2 | 📋 Planned |
| FR-13 | Percussion rhythm transcription (onset detection + grid mapping) | P2 | 📋 Planned |
| FR-14 | User progress tracking across lessons | P3 | 📋 Planned |
| FR-15 | User-uploaded track library management | P3 | 📋 Planned |

### 2.2 Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Inference latency per instrument separation | ≤ 15 seconds (sam-audio-small, 20s clip) |
| NFR-02 | GPU VRAM usage | ≤ 10 GB (allowing reranking=8 on 12 GB GPU) |
| NFR-03 | Max audio clip length per separation | 20 seconds (SAM Audio limitation) |
| NFR-04 | API response time (non-inference) | < 200ms |
| NFR-05 | Supported OS | Windows 10/11, Linux (Debian 12+), macOS (CPU only) |
| NFR-06 | Python version | ≥ 3.11 |
| NFR-07 | API server | FastAPI with async support |
| NFR-08 | Container support | Docker + NVIDIA Container Runtime |

### 2.3 Constraints
- SAM Audio requires HuggingFace model checkpoint access (request approval at `facebook/sam-audio-small`)
- SAM Audio requires NVIDIA GPU with CUDA support (no Apple Silicon / AMD ROCm)
- Maximum 20-second clip per separation (longer tracks must be chunked)
- Perusal (percussion) instruments don't map cleanly to MIDI pitch — need onset-based rhythm transcription
- OpenAI API key required for LLM tutor (can be swapped for Anthropic/local models)

---

## 3. User Stories

### As a salsa beginner:
- I want to hear the **clave pattern** isolated from a salsa track so I can count the 3-2 son pattern
- I want to hear the **conga tumbao** separately so I can tap along with the rhythm
- I want a quiz after the lesson to test my understanding

### As a bachata student:
- I want to hear the **requinto (lead guitar)** isolated so I can learn the melodic patterns
- I want to extract specific **4-bar phrases** to practice repeatedly
- I want the tutor to explain how the guitar interlocks with the segunda

### As a reggaeton producer:
- I want to isolate the **dembow drum machine pattern** from reference tracks
- I want to hear the **bass line** separately to study how it locks with the snare
- I want BPM and genre context so I understand the rhythmic framework

### As a steel pan student:
- I want to isolate the **steel pan** from a calypso recording
- I want the tutor to explain Caribbean musical history and cultural context
- I want to compare how steel pan sounds in calypso vs soca

---

## 4. Success Metrics

| Metric | Target | Measure |
|---|---|---|
| Instrument separation quality | Subjective score ≥ 3.5/5 (SAM Audio benchmark) | SAM Audio benchmarks |
| Lesson completion rate | ≥ 60% of started lessons completed | Step progression tracking |
| Inference success rate | ≥ 95% of separation requests succeed without OOM | Server logs |
| User understanding | ≥ 70% quiz accuracy after lesson | Quiz results |
| API uptime | ≥ 99% when running locally | Self-monitoring |

---

## 5. Release Phases

### Phase 1: Foundation (This PR) ✅
- SAM Audio inference layer (text + span prompts)
- 6-genre curriculum data model
- Structured lesson engine with quiz support
- FastAPI REST server
- LLM tutor with tool-calling
- Docker + GPU deployment
- Unit tests

### Phase 2: Note Transcription (Planned)
- Spotify Basic Pitch integration (audio → MIDI)
- Percussion onset detection (librosa)
- Sheet music / piano roll visualization
- MIDI export for DAW import

### Phase 3: User Experience
- User account / session persistence
- Track library management (upload, tag, organize)
- Progress tracking across lessons
- Discord bot interface for conversational learning
- Web UI with audio player + notation display

### Phase 4: Expansion
- Additional genres (dembow, zouk, kompa, dancehall)
- Multi-instrument simultaneous separation
- Real-time practice feedback (microphone input → compare to reference)
- Community track sharing
- Mobile-friendly responsive web app

---

## 6. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| SAM Audio OOM on GPU | App crash | Use sam-audio-small + clamp reranking to 8 on 12 GB GPU |
| HuggingFace checkpoint access denied | Can't run | Request access early; document process in README |
| SAM Audio quality on Caribbean percussion | Low separation accuracy | Test with real Caribbean recordings; consider fine-tuning |
| 20-second clip limit | Can't process full songs | Auto-chunk longer tracks; recombine results |
| LLM hallucination on music theory | Misinformation | Use structured curriculum data; add fact-check layer |
| OpenAI API costs | Expense | Support swap to local models (Ollama, vLLM) |

---

## 7. Out of Scope (v1)
- Real-time audio processing / effects
- MIDI generation for percussion instruments (Phase 2)
- User authentication / multi-tenancy (Phase 3)
- Mobile native app (Phase 4)
- Video-based visual prompting (future SAM Audio feature)
