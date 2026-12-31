import { useEffect, useRef, useState } from 'react'
import { motion, useReducedMotion } from 'motion/react'
import { Activity, ArrowDownRight, ArrowRight, ArrowUpRight, BookOpen, CalendarDays, CheckCircle2, CircleHelp, House, Leaf, RotateCcw, Sparkles, Zap } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { compareActual, getJson, historyMonths, monthLabel, parseReadings, RequestGate, sriLankaToday, submitForecast, validateTarget, type Forecast } from './logic'

type Page = 'forecast' | 'insights' | 'about'
type Score = { mae: number; rmse: number; r2: number; improvement_pct: number; n: number }
type Candidate = Score & { candidate: string }
type Fold = Score & { candidate: string; fold: string }
type Monthly = Score & { month: string }
type Metrics = {
  improvement: { selected: { candidate: string; development_persistence_mae: number; correction_weight: number; hyperparameters: { depth: number; learning_rate: number; iterations: number } }; pooled_development: Score; retrospective_test: Score & { persistence_mae: number } }
  original: { test: { persistence: { mae: number }; catboost: { mae: number } } }
  comparison: Candidate[]; folds: Fold[]; monthly: Monthly[]
}
type Info = { raw_rows: number; households: number; eligible_six_month_rows: number; final_training_rows: number; student: string; course: string }

const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
const number = (value: number, digits = 1) => value.toLocaleString('en', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const SAMPLE = ['80', '85', '90', '88', '94', '100']

function App() {
  const [page, setPage] = useState<Page>('forecast')
  const [initialDate] = useState(sriLankaToday)
  const [year, setYear] = useState(initialDate.year)
  const [month, setMonth] = useState(initialDate.month)
  const [readings, setReadings] = useState<string[]>(Array(6).fill(''))
  const [forecast, setForecast] = useState<Forecast | null>(null)
  const [submittedReadings, setSubmittedReadings] = useState<number[]>([])
  const [actual, setActual] = useState('')
  const [error, setError] = useState('')
  const [checkingError, setCheckingError] = useState('')
  const [busy, setBusy] = useState(false)
  const [clearMessage, setClearMessage] = useState('')
  const gate = useRef(new RequestGate())
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [info, setInfo] = useState<Info | null>(null)
  const [dataError, setDataError] = useState('')
  const reducedMotion = useReducedMotion()
  const targetKey = `${year}-${String(month).padStart(2, '0')}`
  const labels = historyMonths(year, month)

  useEffect(() => {
    Promise.all([getJson<Metrics>('/api/metrics'), getJson<Info>('/api/project-info')])
      .then(([result, project]) => { setMetrics(result); setInfo(project) })
      .catch(() => setDataError('Project information could not be loaded. Please check the local server.'))
  }, [])

  function updateReading(index: number, value: string) {
    gate.current.invalidate(); setBusy(false); setClearMessage('')
    setReadings(previous => previous.map((item, position) => position === index ? value : item))
    setForecast(null); setActual(''); setError(''); setCheckingError('')
  }

  function updateTarget(nextYear: number, nextMonth: number) {
    if (nextYear === year && nextMonth === month) return
    gate.current.invalidate(); setBusy(false)
    setYear(nextYear); setMonth(nextMonth); setReadings(Array(6).fill(''))
    setForecast(null); setSubmittedReadings([]); setActual(''); setError(''); setCheckingError('')
    setClearMessage('Readings and results were cleared because the forecast month changed.')
  }

  async function handleForecast(event: React.FormEvent) {
    event.preventDefault()
    setError(''); setForecast(null); setActual(''); setCheckingError('')
    let values: number[]
    try { validateTarget(year, month); values = parseReadings(readings) } catch (cause) { setError((cause as Error).message); return }
    const request = gate.current.begin()
    setBusy(true)
    try {
      const result = await submitForecast(year, month, values)
      if (gate.current.isCurrent(request)) { setSubmittedReadings(values); setForecast(result) }
    } catch (cause) { if (gate.current.isCurrent(request)) setError((cause as Error).message) }
    finally { if (gate.current.isCurrent(request)) setBusy(false) }
  }

  const transition = { duration: reducedMotion ? 0 : 0.3 }
  return <div className="app-shell">
    <header className="site-header">
      <button className="brand" onClick={() => setPage('forecast')} aria-label="WattAhead LK home"><span className="brand-mark"><Zap size={20} fill="currentColor" /></span><span>WattAhead <strong>LK</strong></span></button>
      <nav aria-label="Main navigation">
        {([['forecast', 'Overview & Forecast'], ['insights', 'Model Insights'], ['about', 'About']] as const).map(([key, label]) =>
          <button key={key} aria-current={page === key ? 'page' : undefined} onClick={() => setPage(key)}>{label}</button>)}
      </nav>

    </header>

    <main>
      {page === 'forecast' && <motion.div key="forecast" initial={{ opacity: 0, y: reducedMotion ? 0 : 10 }} animate={{ opacity: 1, y: 0 }} transition={transition}>
        <section className="hero">
          <div className="hero-copy"><span className="eyebrow"><span className="eyebrow-dot" /> HOUSEHOLD ENERGY FORECASTING</span><h1>Plan ahead.<br /><em>Consume smarter.</em></h1><p>Turn six recent monthly electricity readings into a clear estimate for the month ahead.</p><a className="hero-cta" href="#forecast-form">Make a forecast <ArrowRight size={17} /></a></div>
          <img className="hero-art" src="/home-energy.svg" alt="Illustrated home with an electricity meter, lights and trees" />
        </section>

        <section className="forecast-layout" id="forecast-form">
          <div className="panel input-panel"><div className="section-heading"><span className="section-icon"><CalendarDays size={20}/></span><div><p className="kicker">STEP 01 · YOUR HISTORY</p><h2>Set up your forecast</h2></div></div>
            <p className="muted">Which month would you like to forecast? We’ll label the six bills needed before it.</p>
            <div className="target-select"><label>Forecast month<select aria-label="Forecast month" value={month} onChange={event => updateTarget(year, Number(event.target.value))}>{months.map((name, index) => <option value={index + 1} key={name}>{name}</option>)}</select></label><label>Year<select aria-label="Forecast year" value={year} onChange={event => updateTarget(Number(event.target.value), month)}>{Array.from({length: Math.max(initialDate.year + 2 - 2022, 5)}, (_, index) => 2022 + index).map(value => <option key={value}>{value}</option>)}</select></label></div>
            {clearMessage && <p className="muted" role="status">{clearMessage}</p>}
            <div className="forecast-period"><span>YOUR FORECAST IS FOR</span><strong>{monthLabel(targetKey)}</strong></div>
            <div className="input-header"><div><h3>Monthly electricity use</h3><p>From oldest to most recent</p></div><span className="count-pill">6 readings</span></div>
            <form onSubmit={handleForecast} noValidate><div className="reading-grid">{labels.map((label, index) => <label className="reading-card" key={label}><span className="reading-position">{String(index + 1).padStart(2, '0')} <span>{index === 5 ? 'LATEST' : ''}</span></span><strong>{monthLabel(label)}</strong><span className="reading-field"><input type="number" min="0" step="any" inputMode="decimal" value={readings[index]} onChange={event => updateReading(index, event.target.value)} aria-label={`${monthLabel(label)} consumption`} placeholder="Enter" /><span>units</span></span></label>)}</div>
              <div className="form-actions"><button type="button" className="text-button" onClick={() => {gate.current.invalidate();setBusy(false);setYear(2024);setMonth(10);setReadings(SAMPLE);setForecast(null);setSubmittedReadings([]);setActual('');setError('');setCheckingError('');setClearMessage('Sample: April–September 2024 readings for October 2024.')}}><Sparkles size={17}/> Try sample readings (2024)</button><button type="button" className="text-button" onClick={() => {gate.current.invalidate();setBusy(false);setReadings(Array(6).fill(''));setForecast(null);setSubmittedReadings([]);setActual('');setError('');setCheckingError('');setClearMessage('')}}><RotateCcw size={16}/> Clear readings</button></div>
              <details className="help"><summary><CircleHelp size={17}/> Where do I find these readings?</summary><p>Use the <strong>consumed units</strong> shown on each monthly electricity bill. Do not enter the bill amount or a cumulative meter reading. A recorded zero is valid; leave no month blank.</p></details>
              {error && <p className="error-message" role="alert">{error}</p>}
              <button className="primary-button" type="submit" disabled={busy}>{busy ? 'Calculating forecast…' : <>Forecast consumption <ArrowRight size={18}/></>}</button>
            </form>
          </div>
          <aside className="side-stack"><div className="insight-card"><span className="insight-icon"><Activity size={22}/></span><p className="kicker">WHY SIX MONTHS?</p><h3>Six readings give the model more context.</h3><p>It uses your recent pattern to adjust the latest reading.</p><span className="insight-accent">6 months · 17 features · 1 forecast</span></div><div className="note-card"><Leaf size={18}/><p>Estimates use reported monthly consumption units. The source’s kW/kWh label is unresolved, and this is not an electricity bill cost estimate.</p></div></aside>
        </section>

        {forecast && <motion.section className="result panel" aria-live="polite" initial={{ opacity: 0, y: reducedMotion ? 0 : 18 }} animate={{ opacity: 1, y: 0 }} transition={transition}>
          <div className="result-top"><div><p className="kicker">YOUR FORECAST · {monthLabel(forecast.target_month).toUpperCase()}</p><h2>Here’s your estimate</h2></div><span className="result-badge"><CheckCircle2 size={16}/> Forecast ready</span></div>
          <div className="result-grid"><div className="result-main"><p>Predicted monthly consumption</p><strong>{number(forecast.estimate, 1)}</strong><span>reported units</span></div><div className="result-detail"><span>PREVIOUS MONTH</span><strong>{number(forecast.persistence, 1)} <small>units</small></strong><span>MODEL CHANGE</span><strong className={forecast.difference > 0 ? 'increase' : 'decrease'}>{forecast.difference > 0 ? <ArrowUpRight size={20}/> : <ArrowDownRight size={20}/>} {number(Math.abs(forecast.difference), 1)} <small>units {forecast.difference > 0 ? 'higher' : forecast.difference < 0 ? 'lower' : 'unchanged'}</small></strong></div></div>
          <div className="chart-wrap"><h3>From recent readings to forecast</h3><p className="muted">The dashed teal segment is the estimate; it is not an observed reading.</p><ResponsiveContainer width="100%" height={260}><LineChart data={[...forecast.historical_months.map((key, index) => ({month: monthLabel(key), observed: submittedReadings[index], forecast: index === 5 ? submittedReadings[index] : null})),{month:monthLabel(forecast.target_month),observed:null,forecast:forecast.estimate}]} margin={{top:12,right:16,left:0,bottom:0}}><CartesianGrid stroke="#e6e9e1" strokeDasharray="3 5"/><XAxis dataKey="month" tick={{fill:'#41534d',fontSize:11}} tickFormatter={value => value.split(' ')[0].slice(0,3)}/><YAxis tick={{fill:'#41534d',fontSize:11}} width={45}/><Tooltip formatter={(value, name) => [`${number(Number(value),1)} reported units`,name]} /><Legend/><Line type="monotone" name="Observed" dataKey="observed" stroke="#174f3f" strokeWidth={3} dot={{r:4}} isAnimationActive={!reducedMotion}/><Line type="monotone" name="Forecast" dataKey="forecast" stroke="#0e9b8f" strokeDasharray="6 5" strokeWidth={3} dot={{r:6,fill:'#0e9b8f'}} connectNulls isAnimationActive={!reducedMotion}/></LineChart></ResponsiveContainer></div>
          {forecast.warnings.map(warning => <p className="warning" key={warning}>{warning}</p>)}
          <details className="help check-forecast"><summary><CheckCircle2 size={18}/> Check your forecast after your bill arrives</summary><p>Compare this individual estimate with your actual consumed units. Nothing you enter here retrains the model.</p><div className="actual-row"><label>Actual consumption for {monthLabel(forecast.target_month)}<input type="number" min="0" step="any" value={actual} onChange={event => {setActual(event.target.value);setCheckingError('')}} placeholder="Enter consumed units" /></label><button type="button" className="secondary-button" onClick={() => {try {compareActual(forecast,actual);setCheckingError('')} catch(cause) {setCheckingError((cause as Error).message)}}}>Compare</button></div>
            {checkingError && <p className="error-message" role="alert">{checkingError}</p>}
            {actual !== '' && !checkingError && (() => {try {const result=compareActual(forecast,actual);return <div className="comparison-grid"><div><span>MODEL ERROR</span><strong>{number(result.absoluteError)} units</strong></div><div><span>ACTUAL</span><strong>{number(Number(actual))} units</strong></div><div><span>PERSISTENCE ERROR</span><strong>{number(result.persistenceError)} units</strong></div><div><span>CLOSER ESTIMATE</span><strong>{result.closer}</strong></div><p>Absolute percentage error: {result.percentageError === null ? 'not defined when actual use is zero' : `${number(result.percentageError)}%`}. Error reduction against persistence: {result.errorReduction === null ? 'not defined when persistence error is zero' : `${number(result.errorReduction)}%`}.</p></div>}catch{return null}})()}
          </details>
        </motion.section>}
        <p className="footer-note">Six consecutive completed readings are required. Accuracy after October 2024 has not been established.</p>
      </motion.div>}

      {page === 'insights' && <motion.div key="insights" initial={{opacity:0,y:reducedMotion?0:10}} animate={{opacity:1,y:0}} transition={transition} className="content-page"><span className="eyebrow">MODEL INSIGHTS</span><h1>How the forecast was evaluated</h1><p className="page-lead">A transparent look at the original comparison, the improvement experiment and the limits of the evidence.</p>{dataError && <p className="error-message">{dataError}</p>}{!metrics && !dataError && <p>Loading evaluation results…</p>}{metrics && <>
        <div className="stat-row"><Stat label="DEVELOPMENT · MATCHED ROWS" value={metrics.improvement.pooled_development.n.toLocaleString()} detail="Expanding-window validation"/><Stat label="MODEL MAE" value={number(metrics.improvement.pooled_development.mae,3)} detail={`Persistence ${number(metrics.improvement.selected.development_persistence_mae,3)}`}/><Stat label="MAE IMPROVEMENT" value={`${number(metrics.improvement.pooled_development.improvement_pct,2)}%`} detail="Same eligible households and months"/></div>
        <div className="panel narrative"><span className="section-icon"><Activity size={20}/></span><div><h2>Why a second experiment?</h2><p>The original three-month CatBoost had test MAE {number(metrics.original.test.catboost.mae,3)}, above persistence at {number(metrics.original.test.persistence.mae,3)}. The next experiment predicted a correction to the latest reading and checked whether six months of history helped. These are different eligible cohorts; their MAE values are not directly comparable.</p></div></div>
        <div className="panel"><div className="panel-heading"><h2>Matched validation comparison</h2><p>All bars below use the same 40,112 six-month-eligible validation observations.</p></div><ResponsiveContainer width="100%" height={310}><BarChart data={[{name:'Persistence',mae:metrics.improvement.selected.development_persistence_mae},{name:'3-month residual',mae:metrics.comparison.find(x=>x.candidate==='residual_3_d4_r0.1_w0.50')?.mae},{name:'6-month residual ★',mae:metrics.improvement.pooled_development.mae}]} margin={{top:10,right:14,left:0,bottom:15}}><CartesianGrid vertical={false} stroke="#e6e9e1"/><XAxis dataKey="name" tick={{fill:'#41534d',fontSize:12}}/><YAxis domain={[0,22]} tick={{fill:'#41534d'}}/><Tooltip formatter={value => [`${number(Number(value),3)} reported units`,'MAE']}/><Bar dataKey="mae" radius={[7,7,0,0]} isAnimationActive={!reducedMotion}><Cell fill="#829a8b"/><Cell fill="#4d9c83"/><Cell fill="#11604c"/><LabelList dataKey="mae" position="top" formatter={(value: unknown) => number(Number(value),3)} fill="#193d32" fontSize={12}/></Bar></BarChart></ResponsiveContainer><p className="muted">MAE (reported units): persistence {number(metrics.improvement.selected.development_persistence_mae,3)} · three-month residual {number(metrics.comparison.find(x=>x.candidate==='residual_3_d4_r0.1_w0.50')!.mae,3)} · selected six-month residual {number(metrics.improvement.pooled_development.mae,3)}.</p></div>
        <div className="panel"><div className="panel-heading"><h2>Expanding-window validation</h2><p>Each fold trains only on earlier target months.</p></div><div className="fold-grid">{['fold_1','fold_2','fold_3'].map((name,index)=>{const item=metrics.folds.find(row=>row.candidate===metrics.improvement.selected.candidate&&row.fold===name);return <div className="fold-card" key={name}><span>FOLD 0{index+1}</span><strong>{item?`${number(item.improvement_pct,2)}%`:'—'}</strong><small>MAE improvement · {item?.n.toLocaleString()} observations</small></div>})}</div></div>
        <div className="stat-row retrospective"><Stat label="RETROSPECTIVE · MATCHED ROWS" value={metrics.improvement.retrospective_test.n.toLocaleString()} detail="May–October 2024"/><Stat label="MODEL / PERSISTENCE MAE" value={`${number(metrics.improvement.retrospective_test.mae,3)} / ${number(metrics.improvement.retrospective_test.persistence_mae,3)}`} detail="Reported consumption units"/><Stat label="MAE IMPROVEMENT" value={`${number(metrics.improvement.retrospective_test.improvement_pct,2)}%`} detail={`RMSE ${number(metrics.improvement.retrospective_test.rmse,3)} · R² ${number(metrics.improvement.retrospective_test.r2,4)}`}/></div>
        <div className="panel"><div className="panel-heading"><h2>Retrospective monthly improvement</h2><p>Teal: lower MAE than persistence. Orange: higher MAE. Four of six months improved.</p></div><ResponsiveContainer width="100%" height={300}><BarChart data={metrics.monthly.map(item=>({month:monthLabel(item.month).slice(0,3),improvement:item.improvement_pct}))} margin={{top:12,right:16,left:0,bottom:0}}><CartesianGrid vertical={false} stroke="#e6e9e1"/><XAxis dataKey="month" tick={{fill:'#41534d'}}/><YAxis tick={{fill:'#41534d'}} unit="%"/><Tooltip formatter={value=>[`${number(Number(value),2)}%`, Number(value) >= 0 ? 'MAE improvement' : 'MAE decline']}/><ReferenceLine y={0} stroke="#3c4e47"/><Bar dataKey="improvement" radius={[5,5,0,0]} isAnimationActive={!reducedMotion}>{metrics.monthly.map(item => <Cell key={item.month} fill={item.improvement_pct >= 0 ? '#147965' : '#b65e32'}/>)}</Bar></BarChart></ResponsiveContainer></div>
        <div className="note-card full"><BookOpen size={20}/><p>Selected model: six consecutive readings, 17 features, CatBoost depth 6, learning rate 0.03, 300 iterations and a 0.50 residual correction weight. The May–October 2024 period had been examined before this improvement experiment, so it is not an independent future-period holdout. R² is a fit measure, not a prediction accuracy percentage.</p></div>
      </>}</motion.div>}

      {page === 'about' && <motion.div key="about" initial={{opacity:0,y:reducedMotion?0:10}} animate={{opacity:1,y:0}} transition={transition} className="content-page"><span className="eyebrow">ABOUT THE PROJECT</span><h1>Built around Sri Lankan household data.</h1><p className="page-lead">A small forecasting study that turns recent bill readings into a next-month estimate.</p>{dataError && <p className="error-message">{dataError}</p>}<div className="about-grid"><div className="panel about-intro"><span className="section-icon"><House size={21}/></span><h2>Why this matters</h2><p>Monthly electricity use varies from household to household. A simple forecast can help a family plan ahead and compare its recent pattern with a model estimate. It is a consumption estimate, not a bill or a promise of savings.</p></div><div className="panel about-intro"><span className="section-icon"><BookOpen size={21}/></span><h2>The RECON-SL dataset</h2><p>The monthly file contains {info?.raw_rows.toLocaleString() ?? '101,575'} records from {info?.households.toLocaleString() ?? '4,063'} LECO households, October 2022–October 2024. Six-month preparation yields {info?.eligible_six_month_rows.toLocaleString() ?? '76,149'} examples; the final model used {info?.final_training_rows.toLocaleString() ?? '52,105'} training rows.</p></div></div><div className="panel about-method"><h2>From readings to a forecast</h2><div className="method-grid"><div><span>01</span><h3>Prepare</h3><p>Parse the monthly records, keep missing and zero readings distinct, and require six consecutive valid months.</p></div><div><span>02</span><h3>Compare</h3><p>Compare persistence with CatBoost on chronological, matched observations.</p></div><div><span>03</span><h3>Predict</h3><p>Use the saved residual model to adjust the latest observed reading. No model is retrained in the app.</p></div></div></div><div className="panel about-sources"><h2>Sources and attribution</h2><p>RECON-SL was published by LIRNEasia using Lanka Electricity Company (LECO) consumption records. Citation: Algama et al. (2025), <em>Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data</em>, DOI: <a href="https://doi.org/10.21227/n1dk-q860" target="_blank" rel="noreferrer">10.21227/n1dk-q860</a>. Licensed under <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>. <a href="https://github.com/LIRNEasia/SL_electricity_consumption" target="_blank" rel="noreferrer">Publisher repository</a> · <a href="https://zenodo.org/records/15023048" target="_blank" rel="noreferrer">Zenodo record</a>.</p><p className="student">{info?.student ?? 'Dahemneth W.M.S.S - 224031A'} · {info?.course ?? 'CM4371 — Machine Learning & Pattern Recognition'}</p></div><div className="note-card full"><CircleHelp size={20}/><p>The source calls monthly consumption “kW”, although energy is usually expressed in kWh; no unit conversion was made. The app does not calculate bills. Historical evaluation reused households, and accuracy beyond October 2024 or for new households has not been established. Six valid consecutive readings are required.</p></div></motion.div>}
    </main>
    <footer className="site-footer"><span><Zap size={15}/> WattAhead LK</span><span>Household energy forecasting · CM4371</span></footer>
  </div>
}

function Stat({label,value,detail}:{label:string;value:string;detail:string}) {return <div className="stat-card"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>}

export default App
