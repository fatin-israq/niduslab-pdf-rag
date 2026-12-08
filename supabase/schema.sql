-- Enable pgcrypto / uuid generation (enabled by default on Supabase)
create extension if not exists pgcrypto;

-- 1. Chat Sessions (anonymous via client_id, or owned by user_id after sign-in)
create table if not exists public.chat_sessions (
    id uuid primary key default gen_random_uuid(),
    client_id text not null,
    user_id uuid references auth.users(id) on delete cascade,
    title text not null default 'New chat',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_chat_sessions_client_id
    on public.chat_sessions (client_id, updated_at desc);

create index if not exists idx_chat_sessions_user_id
    on public.chat_sessions (user_id, updated_at desc);

-- 2. Chat Messages (markdown answer, structured sources, python math trace, latency metrics)
create table if not exists public.chat_messages (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references public.chat_sessions(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    sources jsonb not null default '[]'::jsonb,
    math_trace jsonb,
    metrics jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_chat_messages_session_created
    on public.chat_messages (session_id, created_at asc);

-- Keep updated_at fresh on chat_sessions whenever a message is inserted
create or replace function public.touch_chat_session()
returns trigger
language plpgsql
as $$
begin
    update public.chat_sessions
       set updated_at = now()
     where id = new.session_id;
    return new;
end;
$$;

drop trigger if exists trg_touch_chat_session on public.chat_messages;
create trigger trg_touch_chat_session
after insert on public.chat_messages
for each row execute function public.touch_chat_session();

-- Row Level Security (backend uses service role or verified JWT; RLS protects direct client access)
alter table public.chat_sessions enable row level security;
alter table public.chat_messages enable row level security;

create policy "Users can manage their own sessions"
    on public.chat_sessions
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

create policy "Users can manage messages in their own sessions"
    on public.chat_messages
    for all
    using (
        exists (
            select 1 from public.chat_sessions s
             where s.id = chat_messages.session_id
               and s.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1 from public.chat_sessions s
             where s.id = chat_messages.session_id
               and s.user_id = auth.uid()
        )
    );

-- Explicit table privileges for Supabase roles (required on newer Supabase projects)
grant usage on schema public to anon, authenticated, service_role;
grant all privileges on table public.chat_sessions to service_role;
grant all privileges on table public.chat_messages to service_role;
grant select, insert, update, delete on table public.chat_sessions to authenticated;
grant select, insert, update, delete on table public.chat_messages to authenticated;
