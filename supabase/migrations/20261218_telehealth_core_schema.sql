-- MED-04: Telehealth Core Schema & Role-Based RLS Migration
-- Safe and idempotent: preserves existing public.profiles, Auth triggers, and
-- consultation security while adding patient medical summaries, doctor profiles,
-- full consultation lifecycle columns, and confirmed consultation messages.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE OR REPLACE FUNCTION public.med04_set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$;

-- Helper predicates evaluated with SECURITY INVOKER so RLS on each table remains enforced.
CREATE OR REPLACE FUNCTION public.med04_is_verified_doctor()
RETURNS boolean
LANGUAGE sql
STABLE
AS $$
  SELECT EXISTS (
    SELECT 1
    FROM public.profiles p
    WHERE p.id = auth.uid()
      AND p.role = 'doctor'
  );
$$;

CREATE OR REPLACE FUNCTION public.med04_is_verified_patient()
RETURNS boolean
LANGUAGE sql
STABLE
AS $$
  SELECT EXISTS (
    SELECT 1
    FROM public.profiles p
    WHERE p.id = auth.uid()
      AND p.role = 'patient'
  );
$$;

-- ============================================================================
-- 1. Core public.profiles table & least-privilege RLS policies
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.profiles (
  id uuid PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  full_name text NOT NULL DEFAULT '',
  role text NOT NULL DEFAULT 'patient' CHECK (role IN ('patient', 'doctor')),
  preferred_language text NOT NULL DEFAULT 'Indian Sign Language (ISL)',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

DROP TRIGGER IF EXISTS trg_profiles_updated_at ON public.profiles;
CREATE TRIGGER trg_profiles_updated_at
  BEFORE UPDATE ON public.profiles
  FOR EACH ROW
  EXECUTE FUNCTION public.med04_set_updated_at();

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.profiles FROM anon, PUBLIC;
GRANT SELECT, INSERT ON TABLE public.profiles TO authenticated;
REVOKE UPDATE ON TABLE public.profiles FROM authenticated;
GRANT UPDATE (full_name, preferred_language, updated_at) ON TABLE public.profiles TO authenticated;

DROP POLICY IF EXISTS "profiles_select_own" ON public.profiles;
CREATE POLICY "profiles_select_own"
  ON public.profiles
  FOR SELECT
  TO authenticated
  USING (id = auth.uid());

DROP POLICY IF EXISTS "profiles_insert_own_patient" ON public.profiles;
CREATE POLICY "profiles_insert_own_patient"
  ON public.profiles
  FOR INSERT
  TO authenticated
  WITH CHECK (
    id = auth.uid()
    AND role = 'patient'
  );

DROP POLICY IF EXISTS "profiles_update_own" ON public.profiles;
CREATE POLICY "profiles_update_own"
  ON public.profiles
  FOR UPDATE
  TO authenticated
  USING (id = auth.uid())
  WITH CHECK (id = auth.uid());

DROP POLICY IF EXISTS "profiles_select_doctors_authenticated" ON public.profiles;
CREATE POLICY "profiles_select_doctors_authenticated"
  ON public.profiles
  FOR SELECT
  TO authenticated
  USING (role = 'doctor');

-- ============================================================================
-- 2. Patient Medical & Accessibility Profiles (1:1 with patient profiles)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.patient_profiles (
  id uuid PRIMARY KEY REFERENCES public.profiles(id) ON DELETE CASCADE,
  date_of_birth date,
  blood_group text DEFAULT '',
  allergies text NOT NULL DEFAULT '',
  chronic_conditions text NOT NULL DEFAULT '',
  medications text NOT NULL DEFAULT '',
  emergency_contact_name text NOT NULL DEFAULT '',
  emergency_contact_phone text NOT NULL DEFAULT '',
  communication_notes text NOT NULL DEFAULT 'Communicates via Indian Sign Language (ISL); prefers clear text captions.',
  caption_font_size text NOT NULL DEFAULT 'large' CHECK (caption_font_size IN ('normal', 'large', 'xlarge')),
  high_contrast_captions boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.patient_profiles ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.patient_profiles FROM anon, PUBLIC;
GRANT SELECT, INSERT, UPDATE ON TABLE public.patient_profiles TO authenticated;

DROP TRIGGER IF EXISTS trg_patient_profiles_updated_at ON public.patient_profiles;
CREATE TRIGGER trg_patient_profiles_updated_at
  BEFORE UPDATE ON public.patient_profiles
  FOR EACH ROW
  EXECUTE FUNCTION public.med04_set_updated_at();

DROP POLICY IF EXISTS "patient_profiles_insert_own" ON public.patient_profiles;
CREATE POLICY "patient_profiles_insert_own"
  ON public.patient_profiles
  FOR INSERT
  TO authenticated
  WITH CHECK (
    id = auth.uid()
    AND public.med04_is_verified_patient()
  );

DROP POLICY IF EXISTS "patient_profiles_update_own" ON public.patient_profiles;
CREATE POLICY "patient_profiles_update_own"
  ON public.patient_profiles
  FOR UPDATE
  TO authenticated
  USING (
    id = auth.uid()
    AND public.med04_is_verified_patient()
  )
  WITH CHECK (
    id = auth.uid()
    AND public.med04_is_verified_patient()
  );

-- ============================================================================
-- 3. Doctor Profiles & Availability (1:1 with verified doctor profiles)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.doctor_profiles (
  id uuid PRIMARY KEY REFERENCES public.profiles(id) ON DELETE CASCADE,
  specialization text NOT NULL DEFAULT 'General Telemedicine',
  registration_number text NOT NULL DEFAULT '',
  hospital_or_clinic text NOT NULL DEFAULT '',
  years_experience integer NOT NULL DEFAULT 0 CHECK (years_experience >= 0),
  bio text NOT NULL DEFAULT '',
  languages_spoken text[] NOT NULL DEFAULT ARRAY['English']::text[],
  is_available boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.doctor_profiles ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.doctor_profiles FROM anon, PUBLIC;
GRANT SELECT, INSERT, UPDATE ON TABLE public.doctor_profiles TO authenticated;

DROP TRIGGER IF EXISTS trg_doctor_profiles_updated_at ON public.doctor_profiles;
CREATE TRIGGER trg_doctor_profiles_updated_at
  BEFORE UPDATE ON public.doctor_profiles
  FOR EACH ROW
  EXECUTE FUNCTION public.med04_set_updated_at();

DROP POLICY IF EXISTS "doctor_profiles_select_authenticated" ON public.doctor_profiles;
CREATE POLICY "doctor_profiles_select_authenticated"
  ON public.doctor_profiles
  FOR SELECT
  TO authenticated
  USING (true);

DROP POLICY IF EXISTS "doctor_profiles_insert_own_doctor" ON public.doctor_profiles;
CREATE POLICY "doctor_profiles_insert_own_doctor"
  ON public.doctor_profiles
  FOR INSERT
  TO authenticated
  WITH CHECK (
    id = auth.uid()
    AND public.med04_is_verified_doctor()
  );

DROP POLICY IF EXISTS "doctor_profiles_update_own_doctor" ON public.doctor_profiles;
CREATE POLICY "doctor_profiles_update_own_doctor"
  ON public.doctor_profiles
  FOR UPDATE
  TO authenticated
  USING (
    id = auth.uid()
    AND public.med04_is_verified_doctor()
  )
  WITH CHECK (
    id = auth.uid()
    AND public.med04_is_verified_doctor()
  );

-- ============================================================================
-- 4. Consultations Lifecycle (preserve existing table if present & extend safely)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.consultations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  patient_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
  doctor_id uuid REFERENCES public.profiles(id) ON DELETE SET NULL,
  status text NOT NULL DEFAULT 'requested',
  chief_complaint text NOT NULL DEFAULT '',
  preferred_language text NOT NULL DEFAULT 'Indian Sign Language (ISL)',
  scheduled_at timestamptz,
  started_at timestamptz,
  ended_at timestamptz,
  doctor_notes text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.consultations
  ADD COLUMN IF NOT EXISTS patient_id uuid REFERENCES public.profiles(id) ON DELETE CASCADE,
  ADD COLUMN IF NOT EXISTS doctor_id uuid REFERENCES public.profiles(id) ON DELETE SET NULL,
  ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'requested',
  ADD COLUMN IF NOT EXISTS chief_complaint text NOT NULL DEFAULT '',
  ADD COLUMN IF NOT EXISTS preferred_language text NOT NULL DEFAULT 'Indian Sign Language (ISL)',
  ADD COLUMN IF NOT EXISTS scheduled_at timestamptz,
  ADD COLUMN IF NOT EXISTS started_at timestamptz,
  ADD COLUMN IF NOT EXISTS ended_at timestamptz,
  ADD COLUMN IF NOT EXISTS doctor_notes text NOT NULL DEFAULT '',
  ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now(),
  ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1
    FROM pg_constraint
    WHERE conname = 'consultations_status_check'
      AND conrelid = 'public.consultations'::regclass
  ) THEN
    ALTER TABLE public.consultations
      ADD CONSTRAINT consultations_status_check
      CHECK (status IN ('requested', 'accepted', 'in_progress', 'completed', 'cancelled', 'declined'));
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_consultations_patient_created
  ON public.consultations (patient_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_consultations_doctor_created
  ON public.consultations (doctor_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_consultations_open_requests
  ON public.consultations (status, created_at DESC)
  WHERE doctor_id IS NULL AND status = 'requested';

ALTER TABLE public.consultations ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.consultations FROM anon, PUBLIC;
REVOKE ALL ON TABLE public.consultations FROM authenticated;
GRANT SELECT, INSERT ON TABLE public.consultations TO authenticated;
GRANT UPDATE (doctor_id, status, started_at, ended_at, doctor_notes, updated_at) ON TABLE public.consultations TO authenticated;

DROP TRIGGER IF EXISTS trg_consultations_updated_at ON public.consultations;
CREATE TRIGGER trg_consultations_updated_at
  BEFORE UPDATE ON public.consultations
  FOR EACH ROW
  EXECUTE FUNCTION public.med04_set_updated_at();

CREATE OR REPLACE FUNCTION public.med04_guard_consultations_update()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
  IF auth.uid() IS NOT NULL AND current_setting('med04.rpc_context', true) IS DISTINCT FROM '1' THEN
    IF NEW.id IS DISTINCT FROM OLD.id
       OR NEW.patient_id IS DISTINCT FROM OLD.patient_id
       OR NEW.chief_complaint IS DISTINCT FROM OLD.chief_complaint
       OR NEW.preferred_language IS DISTINCT FROM OLD.preferred_language
       OR NEW.scheduled_at IS DISTINCT FROM OLD.scheduled_at
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
      RAISE EXCEPTION 'Protected consultation metadata fields cannot be modified.'
        USING ERRCODE = '42501';
    END IF;

    IF public.med04_is_verified_doctor() AND OLD.patient_id <> auth.uid() THEN
      -- Doctor lifecycle transitions only
      IF OLD.status = 'requested' AND NEW.status IN ('accepted', 'declined') THEN
        IF NEW.doctor_id IS DISTINCT FROM auth.uid() THEN
          RAISE EXCEPTION 'Doctors can only accept or decline requests for themselves.'
            USING ERRCODE = '42501';
        END IF;
      ELSIF OLD.status = 'accepted' AND NEW.status = 'in_progress' THEN
        IF OLD.doctor_id IS DISTINCT FROM auth.uid() OR NEW.doctor_id IS DISTINCT FROM OLD.doctor_id THEN
          RAISE EXCEPTION 'Only the assigned doctor can start an accepted consultation.'
            USING ERRCODE = '42501';
        END IF;
      ELSIF OLD.status = 'in_progress' AND NEW.status = 'completed' THEN
        IF OLD.doctor_id IS DISTINCT FROM auth.uid() OR NEW.doctor_id IS DISTINCT FROM OLD.doctor_id THEN
          RAISE EXCEPTION 'Only the assigned doctor can complete an active consultation.'
            USING ERRCODE = '42501';
        END IF;
      ELSIF OLD.status = 'completed' AND NEW.status = 'completed' AND OLD.doctor_id = auth.uid() AND NEW.doctor_id IS NOT DISTINCT FROM OLD.doctor_id THEN
        -- Allow updating closing clinical notes only
        NULL;
      ELSE
        RAISE EXCEPTION 'Invalid consultation status transition.'
          USING ERRCODE = '42501';
      END IF;
    ELSE
      -- Patient can only cancel their own requested/accepted consultation
      IF OLD.patient_id IS DISTINCT FROM auth.uid()
         OR NEW.doctor_id IS DISTINCT FROM OLD.doctor_id
         OR NEW.started_at IS DISTINCT FROM OLD.started_at
         OR NEW.ended_at IS DISTINCT FROM OLD.ended_at
         OR NEW.doctor_notes IS DISTINCT FROM OLD.doctor_notes
         OR OLD.status NOT IN ('requested', 'accepted')
         OR NEW.status <> 'cancelled' THEN
        RAISE EXCEPTION 'Patients may only cancel their own requested or accepted consultations.'
          USING ERRCODE = '42501';
      END IF;
    END IF;
  END IF;
  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_consultations_guard_update ON public.consultations;
CREATE TRIGGER trg_consultations_guard_update
  BEFORE UPDATE ON public.consultations
  FOR EACH ROW
  EXECUTE FUNCTION public.med04_guard_consultations_update();

DROP POLICY IF EXISTS "consultations_select_participants_and_queue" ON public.consultations;
CREATE POLICY "consultations_select_participants_and_queue"
  ON public.consultations
  FOR SELECT
  TO authenticated
  USING (
    patient_id = auth.uid()
    OR doctor_id = auth.uid()
    OR (
      doctor_id IS NULL
      AND status = 'requested'
      AND public.med04_is_verified_doctor()
    )
  );

DROP POLICY IF EXISTS "consultations_insert_patient_request" ON public.consultations;
CREATE POLICY "consultations_insert_patient_request"
  ON public.consultations
  FOR INSERT
  TO authenticated
  WITH CHECK (
    patient_id = auth.uid()
    AND status = 'requested'
    AND public.med04_is_verified_patient()
    AND (
      doctor_id IS NULL
      OR EXISTS (
        SELECT 1
        FROM public.profiles d
        WHERE d.id = doctor_id
          AND d.role = 'doctor'
      )
    )
  );

DROP POLICY IF EXISTS "consultations_update_patient" ON public.consultations;
CREATE POLICY "consultations_update_patient"
  ON public.consultations
  FOR UPDATE
  TO authenticated
  USING (
    patient_id = auth.uid()
    AND public.med04_is_verified_patient()
    AND status IN ('requested', 'accepted')
  )
  WITH CHECK (
    patient_id = auth.uid()
    AND public.med04_is_verified_patient()
    AND status = 'cancelled'
  );

DROP POLICY IF EXISTS "consultations_update_doctor" ON public.consultations;
CREATE POLICY "consultations_update_doctor"
  ON public.consultations
  FOR UPDATE
  TO authenticated
  USING (
    public.med04_is_verified_doctor()
    AND (
      doctor_id = auth.uid()
      OR (doctor_id IS NULL AND status = 'requested')
    )
  )
  WITH CHECK (
    public.med04_is_verified_doctor()
    AND (doctor_id = auth.uid() OR doctor_id IS NULL)
  );

-- Now add doctor read policies that reference public.consultations cleanly:
DROP POLICY IF EXISTS "profiles_select_consulting_patients" ON public.profiles;
CREATE POLICY "profiles_select_consulting_patients"
  ON public.profiles
  FOR SELECT
  TO authenticated
  USING (
    public.med04_is_verified_doctor()
    AND EXISTS (
      SELECT 1
      FROM public.consultations c
      WHERE c.patient_id = public.profiles.id
        AND (
          c.doctor_id = auth.uid()
          OR (c.doctor_id IS NULL AND c.status = 'requested')
        )
    )
  );

DROP POLICY IF EXISTS "patient_profiles_select_own_or_assigned_doctor" ON public.patient_profiles;
CREATE POLICY "patient_profiles_select_own_or_assigned_doctor"
  ON public.patient_profiles
  FOR SELECT
  TO authenticated
  USING (
    id = auth.uid()
    OR (
      public.med04_is_verified_doctor()
      AND EXISTS (
        SELECT 1
        FROM public.consultations c
        WHERE c.patient_id = public.patient_profiles.id
          AND c.doctor_id = auth.uid()
          AND c.status IN ('requested', 'accepted', 'in_progress', 'completed')
      )
    )
  );

-- ============================================================================
-- 5. Consultation Messages (patient-confirmed ISL drafts + doctor speech captions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS public.consultation_messages (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  consultation_id uuid NOT NULL REFERENCES public.consultations(id) ON DELETE CASCADE,
  sender_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
  sender_role text NOT NULL CHECK (sender_role IN ('patient', 'doctor')),
  message_type text NOT NULL CHECK (message_type IN ('clinical_confirmed', 'doctor_caption', 'system')),
  content text NOT NULL CHECK (length(trim(content)) > 0),
  isl_glosses text[] NOT NULL DEFAULT ARRAY[]::text[],
  confidence numeric,
  patient_confirmed boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_consultation_messages_consultation_created
  ON public.consultation_messages (consultation_id, created_at ASC);

ALTER TABLE public.consultation_messages ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.consultation_messages FROM anon, PUBLIC;
GRANT SELECT, INSERT ON TABLE public.consultation_messages TO authenticated;

DROP POLICY IF EXISTS "consultation_messages_select_participants" ON public.consultation_messages;
CREATE POLICY "consultation_messages_select_participants"
  ON public.consultation_messages
  FOR SELECT
  TO authenticated
  USING (
    EXISTS (
      SELECT 1
      FROM public.consultations c
      WHERE c.id = consultation_messages.consultation_id
        AND (c.patient_id = auth.uid() OR c.doctor_id = auth.uid())
    )
  );

DROP POLICY IF EXISTS "consultation_messages_insert_participants" ON public.consultation_messages;
CREATE POLICY "consultation_messages_insert_participants"
  ON public.consultation_messages
  FOR INSERT
  TO authenticated
  WITH CHECK (
    sender_id = auth.uid()
    AND (
      message_type <> 'clinical_confirmed'
      OR patient_confirmed = true
    )
    AND EXISTS (
      SELECT 1
      FROM public.consultations c
      JOIN public.profiles p ON p.id = auth.uid()
      WHERE c.id = consultation_messages.consultation_id
        AND p.role = consultation_messages.sender_role
        AND (c.patient_id = auth.uid() OR c.doctor_id = auth.uid())
    )
  );
