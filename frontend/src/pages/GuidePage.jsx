import React, { useState, useEffect, useRef } from 'react'
import {
  Atom, BookOpen, GraduationCap, Calculator, FlaskConical,
  ShieldCheck, Lightbulb, BookMarked, Package, Network, LayoutDashboard,
  Keyboard, Cpu, Info, Star, Zap, HelpCircle, ArrowRight
} from 'lucide-react'

const SECTIONS = [
  { id: 'welcome',       title: 'Welcome',                icon: Atom },
  { id: 'getting-started', title: 'Getting Started',     icon: Star },
  { id: 'research-chat', title: 'Research Chat',          icon: Atom },
  { id: 'teaching',      title: 'Teaching Agent',         icon: GraduationCap },
  { id: 'math',          title: 'Math Solver',            icon: Calculator },
  { id: 'simulation',    title: 'Simulation',             icon: FlaskConical },
  { id: 'verification',  title: 'Verification',           icon: ShieldCheck },
  { id: 'notebook',      title: 'Research Notebook',      icon: BookMarked },
  { id: 'artifacts',     title: 'Artifacts',              icon: Package },
  { id: 'knowledge-graph', title: 'Knowledge Graph',      icon: Network },
  { id: 'dashboard',     title: 'Dashboard',              icon: LayoutDashboard },
  { id: 'shortcuts',     title: 'Keyboard Shortcuts',     icon: Keyboard },
  { id: 'architecture',  title: 'Agent Architecture',     icon: Cpu },
]

function Tip({ children }) {
  return (
    <div className="guide-callout tip">
      <Star size={14} style={{ flexShrink: 0, marginTop: 1 }} />
      <div className="guide-callout-body">{children}</div>
    </div>
  )
}

function Warning({ children }) {
  return (
    <div className="guide-callout warning">
      <Info size={14} style={{ flexShrink: 0, marginTop: 1 }} />
      <div className="guide-callout-body">{children}</div>
    </div>
  )
}

function InfoBox({ children }) {
  return (
    <div className="guide-callout info">
      <HelpCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
      <div className="guide-callout-body">{children}</div>
    </div>
  )
}

function KbdRow({ keys, description }) {
  return (
    <div className="kbd-row">
      <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0, minWidth: 160 }}>
        {keys.map((k, i) => (
          <React.Fragment key={i}>
            <span className="guide-kbd">{k}</span>
            {i < keys.length - 1 && <span style={{ color: 'var(--text-muted)', fontSize: 11 }}>+</span>}
          </React.Fragment>
        ))}
      </div>
      <span style={{ color: 'var(--text-secondary)', fontSize: 13 }}>{description}</span>
    </div>
  )
}

export default function GuidePage() {
  const [activeSection, setActiveSection] = useState('welcome')
  const sectionRefs = useRef({})

  useEffect(() => {
    const observer = new IntersectionObserver(
      entries => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            setActiveSection(entry.target.id)
          }
        })
      },
      { rootMargin: '-20% 0px -60% 0px' }
    )
    Object.values(sectionRefs.current).forEach(ref => ref && observer.observe(ref))
    return () => observer.disconnect()
  }, [])

  const setRef = (id) => (el) => { sectionRefs.current[id] = el }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">User <span>Guide</span></h1>
        <p className="page-subtitle">Everything you need to know about PhysicsResearch AI</p>
      </div>

      <div className="guide-layout">
        {/* TOC */}
        <nav className="guide-toc">
          <div className="guide-toc-title">Contents</div>
          {SECTIONS.map(sec => {
            const Icon = sec.icon
            return (
              <a
                key={sec.id}
                href={`#${sec.id}`}
                className={`guide-toc-item${activeSection === sec.id ? ' active' : ''}`}
                onClick={e => {
                  e.preventDefault()
                  document.getElementById(sec.id)?.scrollIntoView({ behavior: 'smooth' })
                  setActiveSection(sec.id)
                }}
              >
                {sec.title}
              </a>
            )
          })}
        </nav>

        {/* Content */}
        <div className="guide-content">

          {/* Welcome */}
          <section id="welcome" ref={setRef('welcome')} className="guide-section">
            <h2 className="guide-section-title">
              <Atom size={22} color="var(--accent)" />
              Welcome to <span>PhysicsResearch AI</span>
            </h2>
            <p className="guide-p">
              PhysicsResearch AI is a comprehensive, AI-powered research platform designed for physicists, students,
              and researchers. It brings together a suite of specialized agents that can search scientific literature,
              generate hypotheses, solve equations, run simulations, verify claims, and much more.
            </p>
            <p className="guide-p">
              The system is built around a multi-agent architecture where each agent specializes in a specific aspect
              of the scientific process — from literature discovery to hypothesis generation, from mathematical
              extraction to peer review simulation.
            </p>
            <InfoBox>
              PhysicsResearch AI uses local Ollama models combined with external knowledge bases (arXiv, Semantic Scholar,
              OpenAlex) to provide accurate, up-to-date scientific research assistance.
            </InfoBox>
          </section>

          {/* Getting Started */}
          <section id="getting-started" ref={setRef('getting-started')} className="guide-section">
            <h2 className="guide-section-title">
              <Star size={22} color="var(--accent)" />
              Getting <span>Started</span>
            </h2>
            <p className="guide-p">Follow these steps to get up and running:</p>
            <ul className="guide-ul">
              <li><strong>Create a project</strong> — Click the + button in the sidebar next to "Project". Give it a name and optional research topic.</li>
              <li><strong>Start with Research Chat</strong> — Navigate to Research Chat (home page) and enter a research topic.</li>
              <li><strong>Choose an action</strong> — Select Literature Review, Write Paper, or Generate Hypotheses.</li>
              <li><strong>Watch agents work</strong> — The Agent Activity panel shows real-time progress from all agents.</li>
              <li><strong>Explore results</strong> — Use the tabbed interface to switch between Report, Papers, Hypotheses, Gaps, and Quality.</li>
            </ul>
            <Tip>
              Projects help organize your research. Each project has its own papers, notebook entries, and artifacts.
              You can switch between projects at any time using the sidebar.
            </Tip>
          </section>

          {/* Research Chat */}
          <section id="research-chat" ref={setRef('research-chat')} className="guide-section">
            <h2 className="guide-section-title">
              <Atom size={22} color="var(--accent)" />
              Research <span>Chat</span>
            </h2>
            <p className="guide-p">
              The Research Chat is the primary interface for AI-powered scientific research. Enter any physics
              topic and choose from three actions:
            </p>
            <ul className="guide-ul">
              <li><strong>Literature Review</strong> — Searches arXiv, Semantic Scholar, and OpenAlex for relevant papers,
              then synthesizes a comprehensive review with key findings, contradictions, and research gaps.</li>
              <li><strong>Write Research Paper</strong> — Generates a complete research paper draft including abstract,
              introduction, methodology, results, discussion, and references in LaTeX format.</li>
              <li><strong>Generate Hypotheses</strong> — Analyzes existing literature to identify knowledge gaps
              and proposes novel, testable hypotheses with novelty, feasibility, and impact scores.</li>
            </ul>
            <p className="guide-p">
              Results are organized into tabs: Report (the main synthesis), Papers (sources found),
              Hypotheses, Gaps (research opportunities), and Quality (plagiarism & self-evaluation scores).
            </p>
            <Tip>
              Press <span className="guide-kbd">Ctrl</span> + <span className="guide-kbd">Enter</span> to
              run the research without clicking the button.
            </Tip>
            <Warning>
              Research runs can take 30–120 seconds depending on topic complexity and available models.
              The WebSocket connection streams progress in real time.
            </Warning>
          </section>

          {/* Teaching Agent */}
          <section id="teaching" ref={setRef('teaching')} className="guide-section">
            <h2 className="guide-section-title">
              <GraduationCap size={22} color="var(--accent)" />
              Teaching <span>Agent</span>
            </h2>
            <p className="guide-p">
              The Teaching Agent explains physics concepts at four knowledge levels:
            </p>
            <ul className="guide-ul">
              <li><strong>Beginner</strong> — High school level, minimal math, intuitive analogies</li>
              <li><strong>Undergraduate</strong> — First-year university physics, introduces formalism</li>
              <li><strong>Graduate</strong> — Advanced formalism, current research context</li>
              <li><strong>Expert</strong> — Cutting-edge research level, assumes deep domain knowledge</li>
            </ul>
            <p className="guide-p">
              The agent returns an explanation, prerequisites you need to know first, related equations,
              and a concept map showing how the topic connects to broader physics.
            </p>
            <p className="guide-p">
              The <strong>Lesson Plan</strong> tab generates a structured teaching plan for a given topic,
              complete with learning objectives, section breakdown, and time estimates.
            </p>
          </section>

          {/* Math Solver */}
          <section id="math" ref={setRef('math')} className="guide-section">
            <h2 className="guide-section-title">
              <Calculator size={22} color="var(--accent)" />
              Math <span>Solver</span>
            </h2>
            <p className="guide-p">
              The Math Solver can extract equations from natural language, identify physical constants,
              and provide step-by-step solutions.
            </p>
            <ul className="guide-ul">
              <li><strong>Equation extraction</strong> — Identifies LaTeX equations embedded in text descriptions</li>
              <li><strong>Constant identification</strong> — Recognizes common physical constants (c, h, G, k_B, etc.)</li>
              <li><strong>Step-by-step solutions</strong> — Shows the mathematical reasoning process</li>
            </ul>
            <Tip>
              You can paste entire problem descriptions or textbook excerpts. The AI will identify and extract all
              relevant equations automatically.
            </Tip>
          </section>

          {/* Simulation */}
          <section id="simulation" ref={setRef('simulation')} className="guide-section">
            <h2 className="guide-section-title">
              <FlaskConical size={22} color="var(--accent)" />
              Simulation <span>Runner</span>
            </h2>
            <p className="guide-p">
              Run physics simulations with configurable parameters. Available scenarios:
            </p>
            <ul className="guide-ul">
              <li><strong>Projectile Motion</strong> — Initial velocity, launch angle, mass, air resistance</li>
              <li><strong>Simple Pendulum</strong> — Length, initial angle, gravity, damping</li>
              <li><strong>Spring-Mass System</strong> — Mass, spring constant, initial displacement</li>
              <li><strong>Orbital Mechanics</strong> — Central mass, orbital radius, initial velocity</li>
              <li><strong>Wave Propagation</strong> — Amplitude, wavelength, frequency, medium</li>
              <li><strong>Electric Field</strong> — Charge distribution, permittivity, distance</li>
            </ul>
            <p className="guide-p">
              Results include a text output summary, data table of computed values (position, velocity, energy
              at each time step), and summary statistics.
            </p>
          </section>

          {/* Verification */}
          <section id="verification" ref={setRef('verification')} className="guide-section">
            <h2 className="guide-section-title">
              <ShieldCheck size={22} color="var(--accent)" />
              Claim <span>Verification</span>
            </h2>
            <p className="guide-p">
              Submit any physics claim, equation, or statement to be verified against scientific knowledge.
              The system returns one of four verdicts:
            </p>
            <ul className="guide-ul">
              <li><strong style={{ color: 'var(--green)' }}>VERIFIED</strong> — Claim is well-supported by established physics</li>
              <li><strong style={{ color: 'var(--red)' }}>CONTRADICTED</strong> — Claim contradicts known physics or experimental evidence</li>
              <li><strong style={{ color: 'var(--yellow)' }}>UNCERTAIN</strong> — Claim is in an area of active debate or insufficient evidence</li>
              <li><strong style={{ color: 'var(--text-muted)' }}>UNSUPPORTED</strong> — No evidence found to evaluate the claim</li>
            </ul>
            <p className="guide-p">
              Each result includes a confidence score (0–100%), detailed reasoning, related physical laws,
              and supporting or contradicting evidence references.
            </p>
            <Warning>
              The verification system uses AI reasoning and may not catch all edge cases. Always cross-reference
              important claims with primary literature.
            </Warning>
          </section>

          {/* Notebook */}
          <section id="notebook" ref={setRef('notebook')} className="guide-section">
            <h2 className="guide-section-title">
              <BookMarked size={22} color="var(--accent)" />
              Research <span>Notebook</span>
            </h2>
            <p className="guide-p">
              The Research Notebook is your personal scientific journal within a project. It automatically
              logs key discoveries and allows manual entries.
            </p>
            <p className="guide-p">Entry types:</p>
            <ul className="guide-ul">
              <li><strong>Question</strong> — Open research questions</li>
              <li><strong>Discovery</strong> — Notable findings from literature or experiments</li>
              <li><strong>Hypothesis</strong> — Proposed explanations or theories</li>
              <li><strong>Equation</strong> — Important mathematical relations</li>
              <li><strong>Note</strong> — General observations and thoughts</li>
            </ul>
            <p className="guide-p">
              Entries can be tagged for easy filtering. Use the search bar to find entries by keyword.
              The split-panel layout shows the entry list on the left and full content on the right.
            </p>
          </section>

          {/* Artifacts */}
          <section id="artifacts" ref={setRef('artifacts')} className="guide-section">
            <h2 className="guide-section-title">
              <Package size={22} color="var(--accent)" />
              Research <span>Artifacts</span>
            </h2>
            <p className="guide-p">
              Artifacts are versioned outputs generated during research sessions. Each research run may
              produce multiple artifacts:
            </p>
            <ul className="guide-ul">
              <li><strong>Summary</strong> — Research overview documents</li>
              <li><strong>Equation</strong> — Extracted mathematical relationships</li>
              <li><strong>Derivation</strong> — Step-by-step mathematical derivations</li>
              <li><strong>Simulation Graph</strong> — Data from simulation runs</li>
              <li><strong>Lesson Plan</strong> — Generated teaching materials</li>
              <li><strong>Hypothesis</strong> — Proposed research hypotheses with scores</li>
              <li><strong>Report</strong> — Full literature review or research paper drafts</li>
            </ul>
            <p className="guide-p">
              All artifacts can be downloaded. Click any artifact card to expand and see the full content
              along with its version history.
            </p>
          </section>

          {/* Knowledge Graph */}
          <section id="knowledge-graph" ref={setRef('knowledge-graph')} className="guide-section">
            <h2 className="guide-section-title">
              <Network size={22} color="var(--accent)" />
              Knowledge <span>Graph</span>
            </h2>
            <p className="guide-p">
              The Knowledge Graph is a physics ontology — a structured map of physics concepts and their
              relationships. It powers the RAG (Retrieval Augmented Generation) system behind all AI responses.
            </p>
            <ul className="guide-ul">
              <li><strong>Search</strong> — Find any physics concept by name or keyword</li>
              <li><strong>Node Detail</strong> — See a concept's description, type, and all its relations</li>
              <li><strong>Neighborhood</strong> — Explore neighboring concepts one hop away</li>
              <li><strong>Path Finding</strong> — Find the conceptual path between two physics topics</li>
            </ul>
            <InfoBox>
              The ontology is built from physics textbooks and papers. It currently covers classical mechanics,
              quantum mechanics, electromagnetism, thermodynamics, relativity, and particle physics.
            </InfoBox>
          </section>

          {/* Dashboard */}
          <section id="dashboard" ref={setRef('dashboard')} className="guide-section">
            <h2 className="guide-section-title">
              <LayoutDashboard size={22} color="var(--accent)" />
              <span>Dashboard</span>
            </h2>
            <p className="guide-p">The Dashboard (Mission Control) provides real-time system metrics across 8 tabs:</p>
            <ul className="guide-ul">
              <li><strong>Overview</strong> — CPU, RAM, Disk usage, uptime, cache statistics</li>
              <li><strong>Agents</strong> — Live performance for each agent: requests, success rate, latency, health</li>
              <li><strong>Models</strong> — Installed Ollama models with benchmark results</li>
              <li><strong>Workflows</strong> — Recent research workflow timelines and status</li>
              <li><strong>Retrieval</strong> — Vector search latency, cache hit ratio, failure counts</li>
              <li><strong>Learning</strong> — Continuous learning metrics: papers discovered, equations extracted</li>
              <li><strong>Self-Improvement</strong> — AI-generated optimization recommendations based on feedback</li>
              <li><strong>Logs</strong> — System log stream with level filtering</li>
            </ul>
            <Tip>The dashboard auto-refreshes every 10 seconds. Click Refresh to update immediately.</Tip>
          </section>

          {/* Keyboard Shortcuts */}
          <section id="shortcuts" ref={setRef('shortcuts')} className="guide-section">
            <h2 className="guide-section-title">
              <Keyboard size={22} color="var(--accent)" />
              Keyboard <span>Shortcuts</span>
            </h2>
            <div className="space-y-sm">
              <KbdRow keys={['Ctrl', 'Enter']} description="Run research / execute current action" />
              <KbdRow keys={['Escape']}        description="Close modal or dismiss overlay" />
              <KbdRow keys={['Ctrl', '/']}     description="Focus search bar (on applicable pages)" />
              <KbdRow keys={['Tab']}           description="Navigate between form fields" />
              <KbdRow keys={['Enter']}         description="Confirm/submit focused action" />
              <KbdRow keys={['Ctrl', 'C']}     description="Copy selected text or result (native)" />
            </div>
          </section>

          {/* Architecture */}
          <section id="architecture" ref={setRef('architecture')} className="guide-section">
            <h2 className="guide-section-title">
              <Cpu size={22} color="var(--accent)" />
              Agent <span>Architecture</span>
            </h2>
            <p className="guide-p">
              PhysicsResearch AI uses a hierarchical multi-agent system. Each research request flows
              through a pipeline of specialized agents:
            </p>
            <div style={{ marginBottom: 16 }}>
              {[
                { name: 'Director', color: 'var(--accent)', desc: 'Orchestrates the entire pipeline, delegates tasks to specialized agents, and assembles the final result' },
                { name: 'Search Agent', color: 'var(--green)', desc: 'Queries arXiv, Semantic Scholar, and OpenAlex APIs to retrieve relevant papers' },
                { name: 'Knowledge Extraction', color: 'var(--yellow)', desc: 'Extracts key concepts, equations, and findings from paper abstracts and full text' },
                { name: 'Retrieval & Reasoning', color: 'var(--purple)', desc: 'Combines vector search (ChromaDB) with knowledge graph traversal for contextual reasoning' },
                { name: 'Contradiction Detector', color: 'var(--red)', desc: 'Identifies conflicting claims between papers and assigns severity levels' },
                { name: 'Gap Discovery', color: 'var(--orange)', desc: 'Analyzes the literature landscape to identify unexplored research opportunities' },
                { name: 'Hypothesis Generator', color: 'var(--magenta)', desc: 'Proposes novel, testable hypotheses with novelty, feasibility, and impact scores' },
                { name: 'Report Writer', color: 'var(--cyan)', desc: 'Synthesizes all findings into a coherent narrative with LaTeX export support' },
                { name: 'Reflection Agent', color: 'var(--text-secondary)', desc: 'Self-evaluates the report quality and suggests improvements' },
                { name: 'Peer Reviewer', color: 'var(--purple)', desc: 'Simulates academic peer review with structured feedback' },
              ].map((agent, i) => (
                <div key={i} style={{ display: 'flex', gap: 12, padding: '10px 14px', marginBottom: 6, background: 'var(--bg-card)', borderRadius: 'var(--radius-sm)', borderLeft: `3px solid ${agent.color}` }}>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 2 }}>{agent.name}</div>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{agent.desc}</div>
                  </div>
                </div>
              ))}
            </div>
            <InfoBox>
              All agents communicate via WebSocket, which is why you see real-time progress in the Agent
              Activity panel. The Director agent decides which sub-agents to invoke based on the requested action.
            </InfoBox>
          </section>

        </div>
      </div>
    </div>
  )
}
