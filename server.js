import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import { Groq } from 'groq-sdk';
import { createClient } from '@supabase/supabase-js';
import fs from 'fs';

const app = express();
const PORT = process.env.PORT || 3000;

// Clients
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

// SERVICE ROLE and Supabase URL.

const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_ROLE_KEY
);

const upload = multer({ dest: 'uploads/' });

app.use(express.json());
app.use(express.static('public'));

// POST
// Accepts a recorded audio blob, transcribes it, generates an
// AI clinical report, persists both to Supabase, and returns a
// set of proposed EMR field changes for the doctor to review.
app.post('/process-voice', upload.single('audio'), async (req, res) => {
  let renamedPath = null;
  try {
    if (!req.file) return res.status(400).json({ error: 'No audio file received.' });


    const patientId = req.body.patient_id;
    if (!patientId) return res.status(400).json({ error: 'patient_id is required.' });

    //
    renamedPath = `${req.file.path}.webm`;
    fs.renameSync(req.file.path, renamedPath);

    const transcription = await groq.audio.transcriptions.create({
      file: fs.createReadStream(renamedPath),
      model: 'whisper-large-v3-turbo',
      response_format: 'verbose_json',
    });

    const transcript = transcription.text;

    // fetch the patient emr
    const { data: emr } = await supabase
      .from('emr')
      .select('*')
      .eq('patient_id', patientId)
      .single();

    const emrContext = emr
      ? `Current EMR:\n- Conditions: ${emr.conditions || 'None'}\n- Medications: ${emr.medications || 'None'}\n- Allergies: ${emr.allergies || 'None'}\n- Chief Complaint: ${emr.chief_complaint || 'None'}`
      : 'No existing EMR on file.';

    // generate clinical report + soft advice
    const reportCompletion = await groq.chat.completions.create({
      model: 'llama-3.3-70b-versatile',
      messages: [
        {
          role: 'system',
          content: `You are a clinical documentation assistant. Using the patient transcript and their existing EMR context, extract and format:
- Chief Complaint
- History of Present Illness
- Symptoms (onset, duration, severity)
- Medications / Allergies (if mentioned)
- Assessment & Plan
If information is not mentioned, write "Not stated."
Then add a section "Soft Advice:" with brief, cautious guidance for the patient based on their existing conditions and medications.
${emrContext}`,
        },
        { role: 'user', content: transcript },
      ],
    });

    const aiReport = reportCompletion.choices[0].message.content;

    // extract structured EMR field proposals
    // Ask the LLM to return JSON
    const proposalCompletion = await groq.chat.completions.create({
      model: 'llama-3.3-70b-versatile',
      messages: [
        {
          role: 'system',
          content: `You are an EMR field extractor. Given the clinical report below, return ONLY a valid JSON array of proposed EMR field updates. Each element must have:
  { "field_name": "<one of: chief_complaint, history_of_illness, assessment_plan, medications, allergies>", "new_value": "<concise clinical text>" }
Only include fields where the transcript adds new or changed information. Return [] if nothing changed.`,
        },
        { role: 'user', content: aiReport },
      ],
    });

    let proposals = [];
    try {
      const raw = proposalCompletion.choices[0].message.content
        .replace(/```json|```/g, '')
        .trim();
      proposals = JSON.parse(raw);
    } catch {
      // JSon debugging
      console.warn('Could not parse proposal JSON, continuing without proposals.');
    }

    // extract soft advice from the report
    const adviceMatch = aiReport.match(/Soft Advice:\s*([\s\S]*?)(?:\n\n|$)/i);
    const aiAdvice = adviceMatch ? adviceMatch[1].trim() : '';

    // save voice session to Supabase
    const { data: session, error: sessionError } = await supabase
      .from('voice_sessions')
      .insert({ patient_id: patientId, transcript, ai_report: aiReport, ai_advice: aiAdvice })
      .select()
      .single();

    if (sessionError) throw new Error(`Session insert failed: ${sessionError.message}`);

    // save per-field EMR proposals
    if (proposals.length > 0) {
      const proposalRows = proposals.map((p) => ({
        session_id: session.id,
        patient_id: patientId,
        field_name: p.field_name,
        old_value: emr ? emr[p.field_name] || null : null,
        new_value: p.new_value,
      }));

      const { error: propError } = await supabase
        .from('emr_proposals')
        .insert(proposalRows);

      if (propError) console.error('Proposal insert error:', propError.message);
    }

    res.json({
      session_id: session.id,
      userText: transcript,
      aiResponse: aiReport,
      aiAdvice,
      proposals,
    });
  } catch (error) {
    console.error('Error:', error.message);
    res.status(500).json({ error: error.message });
  } finally {
    if (renamedPath && fs.existsSync(renamedPath)) fs.unlinkSync(renamedPath);
    else if (req.file?.path && fs.existsSync(req.file.path)) fs.unlinkSync(req.file.path);
  }
});

// gET /emr/:patientId
// return approved EMR and any pending proposals for a patient.
app.get('/emr/:patientId', async (req, res) => {
  try {
    const { patientId } = req.params;

    const [{ data: emr }, { data: pendingProposals }] = await Promise.all([
      supabase.from('emr').select('*').eq('patient_id', patientId).single(),
      supabase
        .from('emr_proposals')
        .select('*')
        .eq('patient_id', patientId)
        .eq('status', 'pending')
        .order('created_at', { ascending: false }),
    ]);

    res.json({ emr: emr || null, pendingProposals: pendingProposals || [] });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// POST /auth/login
app.post('/auth/login', async (req, res) => {
  try {
    const { email } = req.body;
    if (!email) return res.status(400).json({ error: 'Email is required.' });

    const { data, error } = await supabase
      .from('profiles')
      .select('id, full_name, role, email')
      .eq('email', email.toLowerCase().trim())
      .single();

    if (error || !data) {
      return res.status(404).json({ error: 'Account not found.' });
    }

    res.json({ user: data });

  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});



// getr /doctor/patients
app.get('/doctor/patients', async (req, res) => {
  try {
    const { doctor_id } = req.query;
    if (!doctor_id) return res.status(400).json({ error: 'doctor_id required' });

    const { data, error } = await supabase
      .from('assignments')
      .select(`
        patient:profiles!assignments_patient_id_fkey (
          id, full_name, email, date_of_birth
        )
      `)
      .eq('doctor_id', doctor_id);

    if (error) throw new Error(error.message);

    // For each patient also fetch their pending proposal count
    const patients = await Promise.all(
      (data || []).map(async (row) => {
        const { count } = await supabase
          .from('emr_proposals')
          .select('*', { count: 'exact', head: true })
          .eq('patient_id', row.patient.id)
          .eq('status', 'pending');

        return { ...row.patient, pending_count: count || 0 };
      })
    );

    res.json({ patients });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

//POST /admin/create-patient
app.post('/admin/create-patient', async (req, res) => {
  try {
    const { full_name, date_of_birth, email, doctor_id } = req.body;
    if (!full_name || !email || !doctor_id) {
      return res.status(400).json({ error: 'full_name, email and doctor_id are required.' });
    }

    // 1. Create auth user in Supabas
    const { data: authData, error: authError } = await supabase.auth.admin.createUser({
      email,
      password: 'ChangeMe123!', // temp password 
      email_confirm: true,
    });
    if (authError) throw new Error(authError.message);

    const userId = authData.user.id;

    // 2. Insert profile row
    const { error: profileError } = await supabase
      .from('profiles')
      .insert({ id: userId, full_name, role: 'patient', date_of_birth: date_of_birth || null, email });
    if (profileError) throw new Error(profileError.message);

    // 3. Assign to doctor
    const { error: assignError } = await supabase
      .from('assignments')
      .insert({ patient_id: userId, doctor_id });
    if (assignError) throw new Error(assignError.message);

    // 4. Create blank EMR
    const { error: emrError } = await supabase
      .from('emr')
      .insert({ patient_id: userId, conditions: 'None recorded', medications: 'None', allergies: 'None', chief_complaint: 'None' });
    if (emrError) throw new Error(emrError.message);

    res.json({ success: true, user_id: userId, message: `Account created for ${full_name}` });

  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});
// ── GET /admin/doctors ──────────────────────────────────────
app.get('/admin/doctors', async (req, res) => {
  try {
    const { data, error } = await supabase
      .from('profiles')
      .select('id, full_name')
      .eq('role', 'doctor')
      .order('full_name');

    if (error) throw new Error(error.message);
    res.json({ doctors: data || [] });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// GET /doctor/queue
// Returns all pending proposals for a doctor's assigned patients.
app.get('/doctor/queue', async (req, res) => {
  try {
    const { doctor_id } = req.query;
    if (!doctor_id) return res.status(400).json({ error: 'doctor_id required' });

    // Get all patient IDs assigned to this doctor
    const { data: assignments } = await supabase
      .from('assignments')
      .select('patient_id')
      .eq('doctor_id', doctor_id);

    const patientIds = (assignments || []).map((a) => a.patient_id);
    if (patientIds.length === 0) return res.json({ queue: [] });

    // Get pending proposals with patient profile and session info
    const { data: queue, error } = await supabase
      .from('emr_proposals')
      .select(`
        *,
        patient:profiles!emr_proposals_patient_id_fkey(full_name, date_of_birth),
        session:voice_sessions!emr_proposals_session_id_fkey(transcript, ai_report, ai_advice, submitted_at)
      `)
      .in('patient_id', patientIds)
      .eq('status', 'pending')
      .order('created_at', { ascending: false });

    if (error) throw new Error(error.message);
    res.json({ queue: queue || [] });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// post /doctor/approve
// Doctor approves a proposal.
app.post('/doctor/approve', async (req, res) => {
  try {
    const { proposal_id, doctor_id } = req.body;
    if (!proposal_id || !doctor_id) {
      return res.status(400).json({ error: 'proposal_id and doctor_id required' });
    }

    // Call helper function
    const { error } = await supabase.rpc('apply_emr_proposal', {
      proposal_id,
      doctor_id,
    });

    if (error) throw new Error(error.message);
    res.json({ success: true, message: 'Proposal approved and EMR updated.' });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// ── POST /doctor/decline ───────────────────────────────────────
app.post('/doctor/decline', async (req, res) => {
  try {
    const { proposal_id, doctor_id } = req.body;
    if (!proposal_id || !doctor_id) {
      return res.status(400).json({ error: 'proposal_id and doctor_id required' });
    }

    const { error } = await supabase
      .from('emr_proposals')
      .update({ status: 'declined', reviewed_at: new Date().toISOString(), reviewed_by: doctor_id })
      .eq('id', proposal_id)
      .eq('status', 'pending');

    if (error) throw new Error(error.message);

    // Audit log
    await supabase.from('audit_log').insert({
      actor_id: doctor_id,
      action: 'decline_proposal',
      target_table: 'emr_proposals',
      target_id: proposal_id,
    });

    res.json({ success: true, message: 'Proposal declined.' });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// ── GET /sessions/:patientId ───────────────────────────────────
// Returns a patient's voice session history.
app.get('/sessions/:patientId', async (req, res) => {
  try {
    const { data, error } = await supabase
      .from('voice_sessions')
      .select('id, transcript, ai_advice, status, submitted_at')
      .eq('patient_id', req.params.patientId)
      .order('submitted_at', { ascending: false })
      .limit(20);

    if (error) throw new Error(error.message);
    res.json({ sessions: data || [] });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(PORT, () =>
  console.log(`🌐 MedNote EMR running at http://localhost:${PORT}`)
);